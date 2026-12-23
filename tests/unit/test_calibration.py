"""Small CPU checks. No dataset, tracking service or model fitting required."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir

from dl_fault_analysis.scripts import run_dl_experiment as runner
from dl_fault_analysis.utils import tuning_utils as tuning
from dl_fault_analysis.utils.train_utils import train_one_epoch


@pytest.mark.parametrize("sizes", [(2, 1), (1, 1, 1), (3,)])
def test_loss_is_per_example(sizes):
    x = torch.tensor([[0.], [0.], [1.]])
    batches = list(zip(x.split(sizes), torch.zeros(3).split(sizes)))
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    device = torch.device("cpu")
    assert runner.evaluate(model, batches, device, "regression")["loss"] == pytest.approx(1/3)
    loss = train_one_epoch(model, batches, Mock(), torch.nn.MSELoss(), device, "regression")
    assert loss == pytest.approx(1/3)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[2] / "config")):
        return compose(config_name="main-config", overrides=["training.target_label=y_fault_location"])


@pytest.fixture
def fake_run(monkeypatch):
    """Replace data access and fitting. Return the inputs and the recorded calls."""
    groups = np.repeat(np.arange(20), 2)
    labels = pd.DataFrame({runner.L.SAMPLE_ID: groups, "y_fault_location": groups / 20})
    x = np.zeros((40, 4, 2), dtype="float32")
    calls, actual = [], []

    def calibrate(**kw):
        k = kw["fold_idx"]
        calls.append((k, kw["idx_train"], kw["idx_val"]))
        return 0.001 * (k + 1), 0.01, {"cache_id": str(k)}

    def loaders(**kw):
        actual.append([kw["idx_train"], kw["idx_val"], kw["idx_test"]])
        return [], [], []

    monkeypatch.setattr(runner, "load_windowed_dataset", lambda _: (x, labels, {}))
    monkeypatch.setattr(runner, "maybe_filter_features", lambda **kw: (x, None))
    monkeypatch.setattr(runner, "build_valid_row_indices_hv_double_line_90kv", lambda *_: None)
    monkeypatch.setattr(runner, "tune_lr_wd_on_single_fold", calibrate)
    monkeypatch.setattr(runner, "make_loaders", loaders)
    monkeypatch.setattr(runner, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(runner, "create_model_from_name", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(runner, "train_best_on_val", lambda **kw: None)
    monkeypatch.setattr(runner, "evaluate", lambda *a, **k: {"mae": 0.1})
    monkeypatch.setattr(runner, "predict_on_loader", lambda **kw: ([], [], None))
    monkeypatch.setattr(runner, "save_fold_predictions", lambda **kw: None)
    return groups, calls, actual


@pytest.mark.parametrize("shared", [0, 2, None])
def test_runner_uses_exact_inner_indices(cfg, shared, fake_run, tmp_path):
    cfg.training.calib_fold = shared
    groups, calls, actual = fake_run
    runner.main.__wrapped__(cfg)
    assert [k for k, *_ in calls] == ([shared] if shared is not None else list(range(5)))
    for k, train, val in calls:
        np.testing.assert_array_equal(train, actual[k][0])
        np.testing.assert_array_equal(val, actual[k][1])
    path = next(tmp_path.glob("outputs/run_*/cv5_fold_metrics.csv"))
    frame = pd.read_csv(path)
    for k, (train, val, test) in enumerate(actual):
        split = json.loads((path.parent / "splits" / f"fold{k}_splits.json").read_text())
        for role, indices in zip(("train", "val", "test"), (train, val, test)):
            assert split[role + "_groups"] == sorted(set(groups[indices]))
        assert not set(groups[test]).intersection(groups[np.r_[train, val]])
        source = k if shared is None else shared
        assert frame.loc[k, "calib_fold"] == source
        assert frame.loc[k, "lr_used"] == pytest.approx(0.001 * (source + 1))
    checkpoint = next(tmp_path.rglob("*.pt"))
    ckpt = runner.load_checkpoint_into_model(checkpoint, torch.nn.Linear(1, 1), torch.device("cpu"))
    assert ckpt["selection"]["weight_decay_used"] == 0.01


def test_eval_only_rejects_other_calibration(cfg, fake_run):
    cfg.training.calib_fold = 0
    runner.main.__wrapped__(cfg)
    cfg.training.eval_only = True
    runner.main.__wrapped__(cfg)
    # Without tuning, per-fold runs share the directory of the runs tuned on fold 0.
    cfg.training.calib_fold, cfg.training.tune_lr_wd = None, False
    with pytest.raises(ValueError, match="tuned on fold 0"):
        runner.main.__wrapped__(cfg)


def test_eval_only_accepts_fixed_settings(cfg, fake_run):
    cfg.training.calib_fold, cfg.training.tune_lr_wd = None, False
    runner.main.__wrapped__(cfg)
    cfg.training.eval_only = True
    runner.main.__wrapped__(cfg)


def test_cache_requires_same_protocol_and_split(cfg, monkeypatch, tmp_path):
    x = np.zeros((6, 2, 1))
    y = np.arange(6)
    def fingerprint():
        return tuning.tuning_fingerprint(cfg, x, y, y, None, None)
    original = fingerprint()
    cfg.training.batch_size *= 2
    assert fingerprint() != original
    cfg.training.batch_size //= 2
    x[0, 0, 0] = 1
    assert fingerprint() != original
    x[0, 0, 0] = 0
    args = dict(config=cfg, X_used=x, y_all=y, task_type="regression",
                feature_indices_for_ds=None, valid_row_idx=None, idx_train=y[:3], idx_val=y[3:4],
                fingerprint=original, fold_idx=0, seed=42, F_eff=1, flat_dim=2, out_dim=1,
                criterion=torch.nn.MSELoss(), primary_name="mae", higher_is_better=False,
                lrs=[0.01, 0.001], wds=[0.01], cache_dir=str(tmp_path))
    monkeypatch.setattr(tuning, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(tuning, "make_loaders", lambda **kw: ([], [], []))
    monkeypatch.setattr(tuning, "create_model_from_name", lambda *a, **k: torch.nn.Linear(1, 1))
    fit = Mock()
    monkeypatch.setattr(tuning, "train_best_on_val", fit)
    monkeypatch.setattr(tuning, "evaluate", lambda **kw: {"mae": 1 - fit.call_count % 2})
    tune = tuning.tune_lr_wd_on_single_fold
    result = tune(**args)
    assert result[:2] == (0.01, 0.01)
    assert tune(**args) == result and fit.call_count == 2
    for change in (dict(idx_val=y[4:5]), dict(fold_idx=1), dict(max_epochs=100),
                   dict(lrs=[0.01001, 0.001]), dict(idx_train=y[1:3])):
        assert tune(**(args | change))[2]["cache_id"] != result[2]["cache_id"]
    assert fit.call_count == 12

    blocked = tmp_path / "file"
    blocked.write_text("")
    with pytest.raises(OSError):
        tune(**(args | {"cache_dir": str(blocked)}))
    assert fit.call_count == 12

    monkeypatch.setattr(tuning, "evaluate", lambda **kw: {"mae": float("nan")})
    with pytest.raises(ValueError, match="Non-finite"):
        tune(**(args | {"seed": 43}))


def test_split_manifest_rejects_leakage_and_missing_rows(tmp_path):
    labels = pd.DataFrame({"sample_id": [0, 0, 1, 2]})
    with pytest.raises(ValueError, match="overlapping"):
        runner.save_fold_splits(tmp_path, 0, [0], [1], [2, 3], labels)
    with pytest.raises(ValueError, match="partition"):
        runner.save_fold_splits(tmp_path, 0, [0], [2], [3], labels)


def test_load_legacy_weights(tmp_path):
    model = torch.nn.Linear(1, 1)
    path = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": model.state_dict()}, path)
    restored = torch.nn.Linear(1, 1)
    runner.load_checkpoint_into_model(path, restored, torch.device("cpu"))
    torch.testing.assert_close(restored.weight, model.weight)
