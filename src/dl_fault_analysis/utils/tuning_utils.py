# dl_fault_analysis/utils/tuning_utils.py
from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from dl_fault_analysis.config import MainConfig
from dl_fault_analysis.models.model_utils import create_model_from_name, get_device
from dl_fault_analysis.utils.eval_utils import evaluate
from dl_fault_analysis.utils.logging import get_logger
from dl_fault_analysis.utils.run_utils import _to_jsonable, set_seed
from dl_fault_analysis.utils.train_utils import make_loaders, train_best_on_val

logger = get_logger(__name__)


def _json_dump(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path), delete=False) as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(f.name, path)


def tuning_fingerprint(config: MainConfig, X, y, groups, rows, features) -> str:
    """Bind the cache to the resolved protocol and ordered inputs once per run."""
    settings = [_to_jsonable(section) for section in (
        config.dataset, config.window_extraction, config.model, config.training
    )]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(json.dumps(np.asarray(groups).tolist(), allow_nan=False).encode())
    for values in (X, y, rows, features):
        if values is None:
            digest.update(b"None")
            continue
        a = np.asarray(values)
        digest.update(str((a.shape, a.dtype.str)).encode())
        for start in range(0, len(a), 256):
            digest.update(np.ascontiguousarray(a[start:start + 256]))
    return digest.hexdigest()


def tune_lr_wd_on_single_fold(
    *,
    config: MainConfig,
    X_used: Any,
    y_all: np.ndarray,
    task_type: str,
    feature_indices_for_ds: Any,
    valid_row_idx: Optional[np.ndarray],
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    fingerprint: str,
    fold_idx: int,
    seed: int,
    F_eff: int,
    flat_dim: int,
    out_dim: int,
    criterion: torch.nn.Module,
    primary_name: str,
    higher_is_better: bool,
    lrs: List[float],
    wds: List[float],
    cache_dir: str,
    subsample_ratio: Optional[float] = None,
    max_epochs: Optional[int] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """Select on the supplied inner split. Outer test indices stay with the caller."""
    topology = str(config.dataset.topology)
    target_label = str(config.training.target_label)
    model_name = str(config.model.model_name)

    window_s = float(config.window_extraction.window_length)
    window_ms = int(round(1000.0 * window_s))

    patience = int(getattr(config.training, "patience", 15))
    epochs = int(config.training.epochs) if max_epochs is None else int(max_epochs)
    protocol = (fingerprint, fold_idx, seed, lrs, wds, subsample_ratio, epochs,
                int(config.training.batch_size), patience, primary_name, higher_is_better)
    digest = hashlib.sha256(json.dumps(protocol).encode())
    for indices in (idx_train, idx_val):
        digest.update(str(len(indices)).encode() + b":")
        digest.update(np.asarray(indices, dtype="<i8").tobytes())
    cache_id = digest.hexdigest()
    cache_path = os.path.join(cache_dir, f"tune_{cache_id}.json")
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            d = json.load(f)
        if (d["cache_id"] != cache_id or not np.isfinite(d["best_score"])
                or d["best_lr"] not in lrs or d["best_wd"] not in wds):
            raise ValueError(f"Invalid tuning cache: {cache_path}")
        logger.info("[tuning] Cache hit: %s", cache_path)
        return float(d["best_lr"]), float(d["best_wd"]), d

    # Fail before the search, not after it, if the result cannot be stored.
    os.makedirs(cache_dir, exist_ok=True)
    tempfile.TemporaryFile(dir=cache_dir).close()

    n_train_before = int(len(idx_train))
    n_val = int(len(idx_val))

    # Optional subsampling of TRAIN only (keep VAL intact for stable selection)
    did_subsample = False
    if subsample_ratio is not None and 0.0 < float(subsample_ratio) < 1.0:
        did_subsample = True
        rng = np.random.default_rng(int(seed) + 1337 + int(fold_idx))
        n_take = max(1, int(round(float(subsample_ratio) * len(idx_train))))
        idx_train = rng.choice(idx_train, size=n_take, replace=False).astype(int)

    logger.info(
        "[tuning] Fold=%d split: train_pool=%d | train=%d%s | val=%d | val_size=%.2f | split_seed=%d",
        int(fold_idx),
        n_train_before + n_val,
        int(len(idx_train)),
        f" (subsampled from {n_train_before})" if did_subsample else "",
        n_val,
        float(config.training.val_size),
        int(config.training.split_seed) + int(fold_idx),
    )

    # --------------------------
    # Loaders
    # --------------------------
    device = get_device()
    train_loader, val_loader, _unused = make_loaders(
        X_used=X_used,
        y_all=y_all,
        task_type=task_type,
        feature_indices_for_ds=feature_indices_for_ds,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_val,  # unused
        batch_size=int(config.training.batch_size),
        device=device,
        num_workers=int(config.training.num_workers),
        pin_memory=bool(config.training.pin_memory),
        prefetch_factor=int(config.training.prefetch_factor),
        row_indices=valid_row_idx,
    )

    grid_size = int(len(lrs) * len(wds))
    logger.info(
        "[tuning] Grid size=%d | primary=%s (%s) | epochs=%d | patience=%d | lrs=%s | wds=%s",
        grid_size,
        str(primary_name),
        "higher=better" if bool(higher_is_better) else "lower=better",
        int(epochs),
        int(patience),
        [float(x) for x in lrs],
        [float(x) for x in wds],
    )

    # --------------------------
    # Run grid
    # --------------------------
    trials: List[Dict[str, Any]] = []
    best_trial: Optional[Dict[str, Any]] = None

    for t_idx, (lr, wd) in enumerate(itertools.product(lrs, wds), start=1):
        set_seed(int(seed))

        model = create_model_from_name(
            config,
            n_features=int(F_eff),
            flattened_dim=int(flat_dim),
            out_dim=int(out_dim),
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(lr),
            weight_decay=float(wd),
        )

        logger.info(
            "[tuning] Trial %d/%d | lr=%g wd=%g",
            int(t_idx),
            grid_size,
            float(lr),
            float(wd),
        )

        train_best_on_val(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            task_type=task_type,
            epochs=epochs,
            primary_name=primary_name,
            higher_is_better=higher_is_better,
            binary_threshold=float(config.training.binary_threshold),
            patience=patience,
            print_every=10,  # override default to reduce verbosity during tuning
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            task_type=task_type,
            binary_threshold=float(config.training.binary_threshold),
        )

        score = float(val_metrics[primary_name])
        if not np.isfinite(score):
            raise ValueError(f"Non-finite {primary_name} at lr={lr}, wd={wd}")

        trial = {
            "lr": float(lr),
            "wd": float(wd),
            "score": score,
            "val_metrics": {k: float(v) for k, v in val_metrics.items()},
        }
        trials.append(trial)

        if best_trial is None:
            best_trial = trial
        else:
            best_score = float(best_trial["score"])
            improved = (higher_is_better and score > best_score) or (
                (not higher_is_better) and score < best_score
            )
            if improved:
                best_trial = trial

        if best_trial is not None:
            logger.info(
                "[tuning] Trial %d/%d done | score(%s)=%g | best so far: lr=%g wd=%g score=%g",
                int(t_idx),
                grid_size,
                str(primary_name),
                float(score),
                float(best_trial["lr"]),
                float(best_trial["wd"]),
                float(best_trial["score"]),
            )

        logger.debug("[tuning] Full val_metrics: %s", trial["val_metrics"])

    if best_trial is None:
        raise RuntimeError("Tuning failed: no trials evaluated.")

    logger.info(
        "[tuning] Selected best: lr=%g wd=%g | %s=%g | wrote cache=%s",
        float(best_trial["lr"]),
        float(best_trial["wd"]),
        str(primary_name),
        float(best_trial["score"]),
        cache_path,
    )

    out: Dict[str, Any] = {
        "cache_id": cache_id,
        "batch_size": int(config.training.batch_size),
        "epochs": epochs,
        "topology": topology,
        "target_label": target_label,
        "model_name": model_name,
        "window_ms": int(window_ms),
        "fold_idx": int(fold_idx),
        "seed": int(seed),
        "primary_name": str(primary_name),
        "higher_is_better": bool(higher_is_better),
        "grid": {
            "learning_rate": [float(x) for x in lrs],
            "weight_decay": [float(x) for x in wds],
        },
        "subsample_ratio": subsample_ratio,
        "max_epochs": max_epochs,
        "best_lr": float(best_trial["lr"]),
        "best_wd": float(best_trial["wd"]),
        "best_score": float(best_trial["score"]),
        "trials": trials,
    }

    _json_dump(cache_path, out)
    return float(out["best_lr"]), float(out["best_wd"]), out
