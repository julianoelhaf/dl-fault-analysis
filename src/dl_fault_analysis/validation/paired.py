"""Paired FLI replay audit for single-onset-window supplementary runs."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import yaml

from .frozen import check_test_windows

_LINES = ("Line_1_2_a", "Line_1_2_b", "Line_2_3_a", "Line_2_3_b")
_FIELDS = ("n_splits", "split_seed", "batch_size", "learning_rate", "weight_decay",
           "epochs", "patience", "seeds", "target_label", "tune_lr_wd",
           "feature_groups_include", "val_size")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(run, fold, reference, model, ms):
    directory, config_path = map(Path, run)
    config = yaml.safe_load(config_path.read_bytes())
    training = config["training"]
    _require(config["model"]["model_name"] == model and training["target_label"] == "y_fault_line"
             and training["n_splits"] == 5 and config["dataset"]["topology"] == "hv_double_line_90kv"
             and config["window_extraction"]["window_length"] == ms / 1000, "Wrong experiment")
    settings = [config["seed"], {k: training[k] for k in _FIELDS},
                {k: v for k, v in config["model"].items()
                 if k not in ("model_directory", "models_out_path", "outputs_dir")}]
    split = json.loads((directory / f"splits/fold{fold}_splits.json").read_bytes())
    metrics = pd.read_csv(directory / "cv5_fold_metrics.csv")
    _require(metrics.fold.is_unique and metrics.fold.isin(range(5)).all(), "Invalid metric folds")
    _require(split["fold"] == fold and fold in metrics.fold.values, "Missing fold")
    row = metrics.set_index("fold").loc[fold]
    for role in ("train", "val", "test"):
        key = role + "_groups"
        n = len(reference[key])
        _require(sorted(split[key]) == sorted(reference[key]), f"Different {role} episodes")
        _require(row["n_" + role] == split["n_" + role] == n, "Unexpected window count")

    path = directory / f"preds/fold{fold}.parquet"
    data = path.read_bytes()
    frame = pd.read_parquet(BytesIO(data)).sort_values("sample_id").reset_index(drop=True)
    _require(frame.fold.eq(fold).all() and frame.status.eq("fault_start").all()
             and not frame[["fold", "sample_id", "status", "event_type",
                                    "y_fault_line", "dt_start", "y_true", "y_pred"]].isna().any().any(),
             "Invalid prediction metadata")
    _require(frame.sample_id.tolist() == sorted(reference["test_groups"]), "Wrong test episodes")
    _require(frame.y_pred.isin(range(4)).all() and frame.y_true.isin(range(4)).all()
             and np.isfinite(frame.dt_start).all(), "Invalid classes or times")
    _require(np.array_equal(np.asarray(_LINES)[frame.y_true.to_numpy(dtype=int)],
                            frame.y_fault_line), "Wrong line encoding")
    score = float(f1_score(frame.y_true, frame.y_pred, average="macro", zero_division=0))
    _require(abs(score - row["test/f1_macro"]) <= 1e-10, "Saved F1 mismatch")
    return settings, frame, score, sha256(data).hexdigest()


def paired_fli(left, right, reference, *, model, ms):
    """Compare two maps from fold to (run directory, config path).

    Supply the independent five-fold reference as a dictionary keyed by
    stringified fold number. Each episode must have exactly one onset window.
    The caller identifies the two preprocessing variants from source evidence.
    """
    _require(set(reference) == set("01234"), "Incomplete reference")
    for runs in (left, right):
        _require(all(type(j) is int and j in range(5) for j in runs), "Invalid fold index")
    held = set()
    population = None
    settings = None
    pairs = []
    for j in range(5):
        ref = reference[str(j)]
        groups = [ref[r + "_groups"] for r in ("train", "val", "test")]
        ids = sum(groups, [])
        _require(all(groups) and all(type(i) is int for i in ids) and len(ids) == len(set(ids)),
                 "Overlapping or invalid reference roles")
        if population is None:
            population = set(ids)
        _require(set(ids) == population and not held.intersection(groups[2]), "Invalid test coverage")
        held.update(groups[2])
        records = []
        for runs in (left, right):
            if j in runs:
                cfg, frame, score, digest = _read(runs[j], j, ref, model, ms)
                if settings is None:
                    settings = cfg
                _require(cfg == settings, "Mixed training or model settings")
                records.append((frame, score, digest))
        if len(records) != 2:
            continue
        (a, x, hx), (b, y, hy) = records
        _require(Path(left[j][0]).resolve() != Path(right[j][0]).resolve(), "Duplicate run")
        check_test_windows(a.sample_id, a.y_true, b.sample_id, b.y_true)
        _require(np.array_equal(a.event_type, b.event_type)
                 and np.all(np.abs(a.dt_start - b.dt_start) < 1e-6), "Unmatched onset windows")
        pairs.append(dict(fold=j, left=x, right=y, delta=y-x, left_sha256=hx, right_sha256=hy))
    _require(held == population, "Incomplete held-out coverage")
    result = dict(version=1, model=model, ms=ms, pairs=pairs, complete=len(pairs) == 5,
                  missing_left=sorted(set(range(5)) - set(left)),
                  missing_right=sorted(set(range(5)) - set(right)))
    if result["complete"]:
        for name in ("left", "right", "delta"):
            values = [pair[name] for pair in pairs]
            result[name] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    return result
