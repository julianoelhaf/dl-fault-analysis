"""Cross-check supplementary FC, FLI and FL exports against independent task rows."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_windows(directory, *, task, fold, reference, labels, targets):
    """Check one saved fold, including repeated windows from the same episode.

    Supply the independently selected task rows in original order and encoded
    targets in the same order. FL targets use percent of line length. Saved
    predictions and metrics use fractions. The reference contains independent
    train_groups, val_groups and test_groups for this fold.
    """
    _check(task in ("FC", "FLI", "FL"), "Unknown task")
    _check(type(fold) is int and fold in range(5), "Invalid fold")
    targets = np.asarray(targets)
    _check(targets.shape == (len(labels),) and np.isfinite(targets).all(), "Invalid targets")
    _check(labels.sample_id.dtype.kind in "iu" and not labels.sample_id.isna().any(),
           "Invalid episode IDs")
    _check(not labels.duplicated(["sample_id", "dt_start"]).any(), "Repeated reference window")
    if task != "FC":
        _check(labels.status.eq("fault_start").all(), "Expected onset windows")

    root = Path(directory)
    raw = {"split": (root / f"splits/fold{fold}_splits.json").read_bytes(),
           "metrics": (root / "cv5_fold_metrics.csv").read_bytes(),
           "prediction": (root / f"preds/fold{fold}.parquet").read_bytes()}
    split = json.loads(raw["split"])
    metrics = pd.read_csv(BytesIO(raw["metrics"])).set_index("fold")
    _check(metrics.index.is_unique and metrics.index.isin(range(5)).all()
           and fold in metrics.index and split["fold"] == fold, "Inconsistent metric folds")
    saved = metrics.loc[fold]
    seen = set()
    for role in ("train", "val", "test"):
        key = role + "_groups"
        ids = reference[key]
        _check(len(ids) and all(type(i) is int for i in ids) and len(ids) == len(set(ids))
               and not seen.intersection(ids), "Invalid reference roles")
        seen.update(ids)
        _check(sorted(split[key]) == sorted(ids), f"Different {role} episodes")
        count = int(labels.sample_id.isin(ids).sum())
        _check(saved["n_" + role] == split["n_" + role] == count, "Wrong window count")
    _check(seen == set(labels.sample_id), "Incomplete episode coverage")

    idx = np.flatnonzero(labels.sample_id.isin(reference["test_groups"]))
    frame = pd.read_parquet(BytesIO(raw["prediction"])).sort_values("idx_test")
    _check(frame.idx_test.dtype.kind in "iu" and np.array_equal(frame.idx_test, idx)
           and frame.fold.eq(fold).all() and not frame.fold.isna().any(), "Different test rows")
    expected = labels.iloc[idx]
    for key in ("sample_id", "status", "event_type", "y_fault_line"):
        _check(np.array_equal(frame[key], expected[key]), f"Different {key}")
    _check(np.isfinite(frame.dt_start).all()
           and np.allclose(frame.dt_start, expected.dt_start, atol=1e-6, rtol=0),
           "Different window times")
    truth, pred = frame.y_true.to_numpy(), frame.y_pred.to_numpy()
    _check(np.isfinite(truth).all() and np.isfinite(pred).all(), "Nonfinite values")
    if task == "FL":
        _check(np.all((targets >= 0) & (targets <= 100))
               and np.allclose(truth, targets[idx] / 100, atol=1e-7, rtol=0), "Wrong location")
        score = float(np.mean(np.abs(truth.astype(float) - pred.astype(float))))
        metric = "mae"
    else:
        classes = np.arange(4 if task == "FLI" else 11)
        _check(np.isin(targets, classes).all() and np.isin(pred, classes).all()
               and np.array_equal(truth, targets[idx]), "Wrong class encoding")
        score = float(f1_score(truth, pred, average="macro", zero_division=0))
        metric = "f1_macro"
    _check(abs(score - saved["test/" + metric]) < 1e-6, "Metric mismatch")
    return dict(version=1, task=task, fold=fold, windows=len(idx),
                metric="mae_fraction" if task == "FL" else metric, score=score,
                hashes={k: sha256(v).hexdigest() for k, v in raw.items()})
