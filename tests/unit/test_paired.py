"""Paired evidence fixtures without training."""

import json

import pandas as pd
import pytest

from dl_fault_analysis.validation.paired import _FIELDS, paired_fli


@pytest.fixture
def case(tmp_path):
    ref = {str(i): dict(train_groups=[(i+j) % 5 for j in (2, 3, 4)],
                        val_groups=[(i+1) % 5], test_groups=[i]) for i in range(5)}
    runs = []
    for side in ("a", "b"):
        folder = tmp_path / side
        (folder / "preds").mkdir(parents=True)
        (folder / "splits").mkdir()
        training = dict.fromkeys(_FIELDS, 1)
        training.update(target_label="y_fault_line", n_splits=5)
        cfg = dict(training=training, seed=42, model=dict(model_name="example"),
                   dataset=dict(topology="hv_double_line_90kv"),
                   window_extraction=dict(window_length=.01))
        config = folder / "config.yaml"
        config.write_text(json.dumps(cfg))
        metrics = []
        for j in range(5):
            item = dict(fold=j, n_train=3, n_val=1, n_test=1)
            split = dict(item, **ref[str(j)])
            (folder / f"splits/fold{j}_splits.json").write_text(json.dumps(split))
            metrics.append({**item, "test/f1_macro": 1.0})
            pd.DataFrame([dict(fold=j, sample_id=j, y_true=0, y_pred=0, dt_start=.5,
                               y_fault_line="Line_1_2_a", event_type="a", status="fault_start")]
                         ).to_parquet(folder / f"preds/fold{j}.parquet")
        pd.DataFrame(metrics).to_csv(folder / "cv5_fold_metrics.csv", index=False)
        runs.append({j: (folder, config) for j in range(5)})
    return dict(left=runs[0], right=runs[1], reference=ref, model="example", ms=10)


def test_paired_coverage(case):
    assert paired_fli(**case)["delta"] == {"mean": 0.0, "sd": 0.0}
    del case["right"][3]
    partial = paired_fli(**case)
    assert partial["missing_right"] == [3] and "delta" not in partial


@pytest.mark.parametrize("column,value", [
    ("dt_start", .52), ("sample_id", 9), ("y_pred", 1), ("y_fault_line", "Line_1_2_b"),
])
def test_bad_prediction(case, column, value):
    path = case["right"][0][0] / "preds/fold0.parquet"
    frame = pd.read_parquet(path)
    frame[column] = value
    frame.to_parquet(path)
    with pytest.raises(ValueError):
        paired_fli(**case)


def test_mixed_settings(case):
    path = case["right"][0][1]
    config = json.loads(path.read_text())
    config["training"]["epochs"] = 20
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Mixed"):
        paired_fli(**case)
