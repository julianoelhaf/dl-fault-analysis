"""Small independent window populations and saved predictions."""
import json

import pandas as pd
import pytest

from dl_fault_analysis.validation.windows import audit_windows


def example(path, task):
    for name in ("splits", "preds"):
        (path / name).mkdir()
    labels = pd.DataFrame(dict(sample_id=[0, 1, 2, 2], dt_start=[0., 0., 0., .005],
                               status="fault_start", event_type="A", y_fault_line="L"))
    split = dict(train_groups=[0], val_groups=[1], test_groups=[2])
    counts = dict(fold=0, n_train=1, n_val=1, n_test=2)
    (path / "splits/fold0_splits.json").write_text(json.dumps({**split, **counts}))
    metric = {"test/mae": .125} if task == "FL" else {"test/f1_macro": 1.}
    pd.DataFrame([{**counts, **metric}]).to_csv(path / "cv5_fold_metrics.csv", index=False)
    frame = labels.iloc[2:].copy()
    frame["idx_test"] = [2, 3]
    frame["fold"] = 0
    frame["y_true"] = .25 if task == "FL" else 1
    frame["y_pred"] = .375 if task == "FL" else 1
    frame.iloc[::-1].to_parquet(path / "preds/fold0.parquet")
    return dict(directory=path, task=task, fold=0, labels=labels, reference=split,
                targets=[25 if task == "FL" else 1] * 4)


@pytest.mark.parametrize("task", ["FC", "FLI", "FL"])
def test_multi_window(tmp_path, task):
    record = audit_windows(**example(tmp_path, task))
    assert record["score"] == (.125 if task == "FL" else 1.)
    assert record["windows"] == 2
    assert set(record["hashes"]) == {"metrics", "split", "prediction"}


@pytest.mark.parametrize("field,value", [
    ("idx_test", 2), ("dt_start", .2), ("fold", 1), ("y_true", 25),
    ("y_pred", 1.), ("sample_id", 1),
])
def test_reject_inconsistent_exports(tmp_path, field, value):
    inputs = example(tmp_path, "FL")
    path = tmp_path / "preds/fold0.parquet"
    frame = pd.read_parquet(path)
    frame[field] = value
    frame.to_parquet(path)
    with pytest.raises(ValueError):
        audit_windows(**inputs)
