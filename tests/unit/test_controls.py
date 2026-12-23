"""Training-free control and export contract tests."""
import json

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import pytest

from dl_fault_analysis.controls import configure, prepare_inputs, finish
from dl_fault_analysis.scripts.control_report import summarize, native_records
from dl_fault_analysis.data.data_utils import WindowedDataset
from dl_fault_analysis.validation.windows import audit_windows
from test_window_evidence import example


def cfg():
    return OmegaConf.create(dict(
        seed=42, control="N6-FC-std", control_fold=0, control_splits="splits",
        model=dict(model_name="cnn_lstm_classifier"), tracking=dict(use_wandb=False),
        training=dict(eval_only=False),
        dataset=dict(topology="hv_double_line_90kv", sampling_frequency=6400),
        window_extraction=dict(window_length=.05, period_of_interest=.08, step_length_seconds=.005)))


def test_preset():
    config = cfg()
    control = configure(config)
    assert control.mode == "std" and control.task == "FC"
    assert config.training.weight_decay == .01
    assert config.training.learning_rate == .0001
    assert not config.training.tune_lr_wd
    assert config.window_extraction.crop_boundary == "recorded_timestamps"
    assert configure(OmegaConf.create({})) is None
    with pytest.raises(ValueError):
        control.folds([0, 1, 2])


def test_raw_loader():
    x = np.arange(48, dtype=np.float32).reshape(1, 1, 48)
    args = dict(X=x, y=np.array([0]), indices=np.array([0]), task_type="binary")
    np.testing.assert_array_equal(WindowedDataset(**args, apply_minmax=False)[0][0].numpy(), x[0])
    assert WindowedDataset(**args)[0][0].max().item() == 1.


def test_control_receipt(tmp_path, monkeypatch):
    config = cfg()
    config.control = "N3"
    control = configure(config)
    x = np.zeros((3, 320, 48), dtype=np.float32)
    roles = tuple(np.array([i]) for i in range(3))
    prepare_inputs(control, config, tmp_path, x, None, None, np.arange(3), roles)
    monkeypatch.setattr("dl_fault_analysis.data.window_io.generate_paths",
                        lambda c: (None, tmp_path / "control.yaml"))
    (tmp_path / "splits").mkdir()
    (tmp_path / "preds").mkdir()
    counts = dict(fold=0, n_train=1, n_val=1, n_test=1)
    split = dict(counts, train_groups=[0], val_groups=[1], test_groups=[2])
    (tmp_path / "splits/fold0_splits.json").write_text(json.dumps(split))
    labels = pd.DataFrame(dict(sample_id=[0, 1, 2], dt_start=0., status="fault_start",
                               event_type="test", y_fault_line="Line_1_2_a"))
    labels.iloc[2:].assign(fold=0, idx_test=2, y_true=0, y_pred=0).to_parquet(
        tmp_path / "preds/fold0.parquet")
    metric = tmp_path / "cv5_fold_metrics.csv"
    pd.DataFrame([{**counts, "test/f1_macro": 1.}]).to_csv(metric, index=False)
    finish(control, config, tmp_path, labels, np.zeros(3), roles)
    assert native_records(tmp_path)[0]["score"] == 1
    metric.write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        native_records(tmp_path)


@pytest.mark.parametrize("native", [True, False])
def test_complete_grid(tmp_path, native):
    records = []
    for task in ("FC", "FLI", "FL"):
        metric = "mae_fraction" if task == "FL" else "macro_f1"
        if native:
            (tmp_path / task).mkdir()
            metric = audit_windows(**example(tmp_path / task, task))["metric"]
        for ms in (10, 50):
            for family in ("gru", "cnn_lstm", "inceptiontime"):
                for mode in ("std", "raw" if task == "FLI" else "mm"):
                    for fold in range(5):
                        records.append(dict(task=task, ms=ms, mode=mode, fold=fold,
                            model=family + ("_regressor" if task == "FL" else "_classifier"),
                            metric=metric,
                            missing=[], failed=[], hashes={"prediction": "a"*64},
                            score=.1 if mode == "std" else .2))
    pairs, summary = summarize(records)
    assert len(pairs) == 90 and len(summary) == 18
    assert (summary.query("task == 'FL'").delta_mean == -10).all()
    with pytest.raises(ValueError):
        summarize(records[:-1])
    with pytest.raises(ValueError):
        summarize(records[:-1] + [records[0]])
