"""Verify what reaches the DL model when the public reader loads a paper-style partition."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from dl_fault_analysis.data.data_utils import WindowedDataset, load_windowed_dataset
from dl_fault_analysis.data.features import maybe_filter_features
from dl_fault_analysis.data.window_io import generate_paths

TOPOLOGY = "hv_double_line_90kv"
GROUPS = {"lines": [4, 1], "currents": [1, 3], "voltages": [0, 2, 4]}
SELECTED = [4, 1, 3]


def write_partition(directory, labels, samples, offset=0):
    """Write a manifest-free triplet without using the path resolver under test."""
    directory.mkdir(exist_ok=True)
    tag = {64: "0p010", 128: "0p020"}[samples]
    stem = f"{TOPOLOGY}_W{tag}_S0p005"
    shape = (len(labels), samples, 5)
    row, timestep, channel = (
        np.arange(1, count + 1, dtype=np.float32).reshape(view)
        for count, view in zip(shape, [(-1, 1, 1), (1, -1, 1), (1, 1, -1)])
    )
    # A row-dependent waveform survives per-window min/max normalization.
    signal = row**2 * channel**3 + row * timestep * channel**2 + timestep**2 + offset
    metadata = {
        "dtype": "float32",
        "shape": list(shape),
        "feature_names": [f"measurement-{index}" for index in range(shape[-1])],
        "feature_groups": GROUPS,
    }
    signal.tofile(directory / f"X_{stem}.raw")
    labels.to_parquet(directory / f"y_{stem}.parquet", index=False)
    (directory / f"X_{stem}.raw.meta.json").write_text(json.dumps(metadata))
    return signal, metadata


@pytest.fixture
def partition(tmp_path):
    directory = tmp_path / "windows"
    labels = pd.DataFrame(
        {
            "sample_id": np.repeat(np.arange(1, 13), 4),
            "window_idx": np.tile(np.arange(4), 12),
            "event_type": "flt_3ph_shc",
            "status": ["clean", "fault_start", "fault_start", "in_fault"] * 12,
            "dt_start": [-0.010, -0.005, -0.0025, 0.005] * 12,
            "y_fault_line": "Line_1_2_a",
            "y_fault_location": np.repeat(np.arange(1, 13) * 5, 4).astype(np.float32),
        }
    )
    signal, metadata = write_partition(directory, labels, 64)
    config = SimpleNamespace(
        dataset=SimpleNamespace(
            dataset_directory=str(tmp_path), topology=TOPOLOGY, sampling_frequency=6400
        ),
        window_extraction=SimpleNamespace(
            windows_local_dir=directory.name, window_length=0.010, step_length_seconds=0.005
        ),
    )
    return directory, config, labels, signal, metadata


def snapshot(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.mark.parametrize("absolute", [False, True])
def test_selects_configured_legacy_partition(partition, absolute):
    directory, config, labels, signal, metadata = partition
    second, _ = write_partition(directory, labels, 128, offset=500)
    before = snapshot(directory)
    if absolute:
        config.window_extraction.windows_local_dir = str(directory)
    waveform, actual_labels, actual_meta = load_windowed_dataset(config)
    assert isinstance(waveform, np.memmap)
    assert not waveform.flags.writeable
    assert waveform.dtype == np.dtype("float32")
    np.testing.assert_array_equal(waveform, signal)
    pd.testing.assert_frame_equal(actual_labels, labels, check_exact=True)
    assert actual_meta == {
        "topology": TOPOLOGY,
        "sampling_frequency": 6400.0,
        "window_length": 0.010,
        "view": "global",
        "n_samples": len(labels),
        "feature_names": metadata["feature_names"],
        "feature_meta": metadata,
        "feature_groups": GROUPS,
    }

    config.window_extraction.window_length = 0.020
    waveform, _, _ = load_windowed_dataset(config)
    np.testing.assert_array_equal(waveform, second)
    config.window_extraction.window_length = 0.050
    assert generate_paths(config) == (
        str(directory / f"X_{TOPOLOGY}_W0p050_S0p005.raw"),
        str(directory / f"y_{TOPOLOGY}_W0p050_S0p005.parquet"),
    )
    assert snapshot(directory) == before


@pytest.mark.parametrize("failure", ["missing", "truncated"])
def test_failed_read_leaves_files_untouched(partition, failure):
    directory, config, *_ = partition
    raw = Path(generate_paths(config)[0])
    if failure == "missing":
        raw.unlink()
        error, message = FileNotFoundError, raw.name
    else:
        raw.write_bytes(raw.read_bytes()[:-1])
        error, message = RuntimeError, "Inconsistent memmap size"
    before = snapshot(directory)
    with pytest.raises(error, match=message):
        load_windowed_dataset(config)
    assert snapshot(directory) == before
    if failure == "missing":
        config.window_extraction.windows_local_dir = "missing-directory"
        with pytest.raises(FileNotFoundError):
            load_windowed_dataset(config)
        assert not (directory.parent / "missing-directory").exists()


@pytest.mark.parametrize("materialize", [False, True])
def test_model_input_keeps_channel_and_filtered_row_order(partition, materialize):
    _, config, labels, signal, _ = partition
    waveform, actual_labels, meta = load_windowed_dataset(config)
    model_input, indices = maybe_filter_features(
        waveform, meta, ["lines", "currents"], materialize=materialize
    )
    if materialize:
        assert indices is None
        np.testing.assert_array_equal(
            model_input, signal[:, :, SELECTED], err_msg="channel order"
        )
    else:
        assert indices == SELECTED, "channel order"

    source_rows = np.array([1, 9, 22])
    order = [2, 0]
    dataset = WindowedDataset(
        model_input,
        actual_labels.iloc[source_rows]["y_fault_location"].to_numpy(),
        indices=np.array(order),
        task_type="regression",
        feature_indices=indices,
        row_indices=source_rows,
    )
    for index, row in enumerate(source_rows[order]):
        tensor, target = dataset[index]
        expected = signal[int(row)][:, SELECTED]
        scaled = 2 * (expected - expected.min()) / (expected.max() - expected.min()) - 1
        np.testing.assert_allclose(
            tensor.numpy(), scaled, rtol=0, atol=2e-7, err_msg="tensor-to-target alignment"
        )
        assert target.item() == labels.iloc[row]["y_fault_location"]


def test_localization_training_preserves_groups_and_target_alignment(tmp_path, partition):
    directory, _, labels, _, _ = partition
    output = tmp_path / "training"
    checkpoints = tmp_path / "checkpoints"
    args = [
        sys.executable, "-m", "dl_fault_analysis.scripts.run_dl_experiment",
        "dataset=hv_double_line_90kv",
        f"dataset.dataset_directory={tmp_path}",
        f"window_extraction.windows_local_dir={directory}",
        "window_extraction.window_length=0.010",
        "window_extraction.step_length_seconds=0.005",
        "training.target_label=y_fault_location",
        "training.feature_groups_include=[lines,currents]",
        "training.n_splits=2",
        "training.epochs=1",
        "training.seeds=[42]",
        "training.num_workers=0",
        "training.pin_memory=false",
        "training.tune_lr_wd=false",
        "tracking.use_wandb=false",
        "model.model_name=gru_regressor",
        "model.hidden_size=8",
        "model.num_layers=1",
        "model.dropout=0.0",
        f"training.ckpt_dir={checkpoints}",
        f"+training.out_dir={output}",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    completed = subprocess.run(
        args, cwd=tmp_path, env=dict(os.environ, WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES=""),
        text=True, capture_output=True, timeout=120,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"

    metrics_path, = output.glob("*/cv5_fold_metrics.csv")
    run = metrics_path.parent
    metrics = pd.read_csv(metrics_path).set_index("fold")
    assert set(metrics.index) == {0, 1}
    expected = labels.loc[labels["status"] == "fault_start"].reset_index(drop=True)
    all_groups = set(expected["sample_id"])
    held_out = []
    for fold in (0, 1):
        split = json.loads((run / "splits" / f"fold{fold}_splits.json").read_text())
        groups = [set(split[f"{part}_groups"]) for part in ("train", "val", "test")]
        train, val, test = groups
        assert all(groups) and not (train & val or train & test or val & test), "episode isolation"
        assert set.union(*groups) == all_groups
        for part, episodes in zip(("train", "val", "test"), groups):
            assert split[f"n_{part}"] == expected["sample_id"].isin(episodes).sum()
        held_out.extend(test)

        predictions = pd.read_parquet(run / "preds" / f"fold{fold}.parquet")
        assert predictions["fold"].eq(fold).all()
        assert set(predictions["sample_id"]) == test
        assert sorted(predictions["idx_test"]) == expected.index[
            expected["sample_id"].isin(test)
        ].tolist()
        reference = expected.iloc[predictions["idx_test"]].reset_index(drop=True)
        for column in ("sample_id", "status", "dt_start"):
            np.testing.assert_array_equal(predictions[column], reference[column])
        np.testing.assert_allclose(
            predictions["y_true"], reference["y_fault_location"] / 100, rtol=0, atol=1e-7
        )
        assert np.isfinite(predictions["y_pred"]).all()
        mae = (predictions["y_true"] - predictions["y_pred"]).abs().mean()
        assert metrics.loc[fold, "test/mae"] == pytest.approx(mae)
    assert sorted(held_out) == sorted(all_groups), "each episode is held out once"
    saved = [torch.load(path, map_location="cpu", weights_only=False)
             for path in checkpoints.rglob("*.pt")]
    assert len(saved) == 2
    for checkpoint in saved:
        assert checkpoint["selected_feature_indices"] == SELECTED
        assert checkpoint["target_label"] == "y_fault_location"
