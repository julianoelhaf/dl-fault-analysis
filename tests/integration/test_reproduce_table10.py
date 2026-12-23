"""Check the real Table 10 pipeline without downloading the full release."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from filelock import FileLock
from gridwaveforms import open_windows

from dl_fault_analysis.scripts import reproduce_table10 as table
from dl_fault_analysis.scripts import run_impedance_baseline as baseline_module
from dl_fault_analysis.scripts.run_impedance_baseline import ImpedanceConfig, run_impedance_baseline


def _write_episode(directory):
    time = np.round(np.arange(1, 6401) / 6400, 6)
    angles = 2 * np.pi * 50 * time[:, None] - np.arange(3) * 2 * np.pi / 3
    frame = pd.DataFrame({"time_s": time})
    z1 = complex(1, 4)
    for terminal in table.TERMINALS:
        is_receiving = terminal == "Bus_2_Line_01_02A"
        current = 40 if is_receiving else 60
        distance = 0.75 if is_receiving else 0.25
        voltage = 1000 + distance * z1 * current
        for quantity, unit, phasor in (("cur", "A", current), ("vol", "V", voltage)):
            signal = np.real(phasor * np.exp(1j * angles))
            for phase in range(1, 4):
                frame[f"{terminal}_{quantity}_L{phase}_{unit}"] = signal[:, phase - 1]
    row = {
        "sample_id": 5309,
        "t_evnt_start": 0.316250002340377,
        "sc_type": 0,
        "phase_select": 0,
        "fault_target": "Line_1_2_a",
        "sc_location": 25.0,
        "fault_resistance": 1.0,
        "line_1_2_a_length": 10.0,
        "line_1_2_a_rline": .1,
        "line_1_2_a_xline": .4,
        "line_1_2_a_rline0": .3,
        "line_1_2_a_xline0": .8,
    }
    pd.DataFrame([row]).to_csv(directory / table.LABELS, index=False)
    return frame


def _seal(data, monkeypatch):
    monkeypatch.setattr(table, "RELEASE_MD5", {
        name: hashlib.md5((data / name).read_bytes(), usedforsecurity=False).hexdigest()
        for name in (table.ARCHIVE, table.LABELS)
    })


@pytest.fixture()
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(table, "EPISODES", 1)
    monkeypatch.setitem(table.WINDOW_COUNTS, 50, (23, 9, 16))
    data = tmp_path / "downloads"
    data.mkdir()
    frame = _write_episode(data)
    original = tmp_path / "episode.pkl"
    frame.to_pickle(original)
    with ZipFile(data / table.ARCHIVE, "w") as archive:
        archive.write(original, "nested/5309_sample_hv_double_line_90kv.pkl")
    _seal(data, monkeypatch)
    return data, frame


def _build(data, work):
    table.main(["build", "--data-dir", str(data), "--work-dir", str(work)])
    raw, = (work / "windows" / "PROTECT-90").glob("X_*.raw")
    return raw


def _baseline(raw, work, dest):
    return run_impedance_baseline(ImpedanceConfig(
        base_dir=str(raw.parent), stem=raw.stem, csv_path=str(work / "input" / table.LABELS),
        out_dir=str(dest),
    ))


@pytest.mark.parametrize("producer", table.PREVIOUS_REVISIONS)
def test_previous_producer_identity(release, tmp_path, producer):
    import json

    data, _ = release
    work = tmp_path / "previous"
    raw = _build(data, work)
    path = table._receipt_path(raw)
    saved = json.loads(path.read_bytes())
    assert saved["gridwaveforms_revision"] == table.GRIDWAVEFORMS_REVISION
    saved["gridwaveforms_revision"] = producer
    path.write_text(json.dumps(saved))
    before = path.read_bytes()
    assert table._verify(work, 50) == raw
    assert before == path.read_bytes()
    saved["raw_sha256"] = "invalid"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="raw_sha256"):
        table._verify(work, 50)


def test_build_verify_and_reproduce_table10(release, tmp_path):
    data, frame = release
    work = tmp_path / "work"
    raw = _build(data, work)
    assert raw.stem.endswith("_recorded_timestamps")
    windows = open_windows(raw)
    assert windows.x.shape == (23, 320, 48)
    assert frame["time_s"].iloc[1512] == 0.236406
    expected = frame.drop(columns="time_s").iloc[1512:1832].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(windows.x[0], expected)
    assert windows.labels["window_start_time"].iloc[0] == pytest.approx(0.236406, abs=1e-8)
    table.main(["verify", "--work-dir", str(work)])
    archived = tmp_path / "expected"
    expected_results = _baseline(raw, work, archived)
    reference = expected_results["aggregate"].set_index(["protocol", "method"])
    assert reference.loc[("per_window", "double_ended"), "n"] == 9
    assert reference.loc[("per_episode", "double_ended"), "n"] == 1
    assert reference.loc[("per_episode", "double_ended"), "mae"] < 0.001
    table.main(["run", "--work-dir", str(work), "--reference-dir", str(archived)])
    predictions = pd.read_parquet(work / "table10" / "predictions.parquet")
    assert predictions.groupby("protocol").size().to_dict() == {"per_episode": 1, "per_window": 9}
    with pytest.raises(SystemExit):
        table.main(["run", "--work-dir", str(work), "--reference-dir", str(archived)])


def test_baseline_falls_back_to_latest_eligible_window(release, tmp_path, monkeypatch):
    data, _ = release
    work = tmp_path / "work"
    raw = _build(data, work)
    labels_file = raw.with_name(raw.stem.replace("X_", "y_", 1) + ".parquet")
    labels = pd.read_parquet(labels_file)
    labels.loc[labels["status"].eq("in_fault"), "status"] = "cleared_fault"
    labels.to_parquet(labels_file)
    expected_idx = labels.loc[labels["y_fault_present"].eq(1), "window_start_time"].idxmax()
    original = baseline_module._run_protocol
    selected = {}

    def record(waveforms, rows, params, samples_per_cycle, protocol):
        selected[protocol] = rows.index.tolist()
        return original(waveforms, rows, params, samples_per_cycle, protocol)

    monkeypatch.setattr(baseline_module, "_run_protocol", record)
    _baseline(raw, work, tmp_path / "fallback")
    assert selected["per_episode"] == [expected_idx]
    assert selected["per_window"] == labels.index[labels.status.eq("fault_start")].tolist()


def test_reuse_detects_a_changed_staged_recording(release, tmp_path, capsys):
    data, _ = release
    work = tmp_path / "work"
    _build(data, work)
    staged, = (work / "input" / "preprocessed_data").glob("*.pkl")
    with staged.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(SystemExit, match="1"):
        _build(data, work)
    assert "staged episode differs" in capsys.readouterr().err


def test_build_leaves_an_active_workspace_alone(release, tmp_path, capsys):
    data, _ = release
    work = tmp_path / "work"
    work.mkdir()
    with FileLock(work / ".table10.lock"):
        with pytest.raises(SystemExit, match="1"):
            _build(data, work)
    assert "another command is using" in capsys.readouterr().err
    assert not (work / "input").exists()


@pytest.mark.parametrize("problem", ["duplicate", "missing", "membership", "checksum"])
def test_bad_release_never_publishes_input(release, tmp_path, monkeypatch, capsys, problem):
    data, _ = release
    if problem == "duplicate":
        with ZipFile(data / table.ARCHIVE, "a") as archive:
            archive.write(tmp_path / "episode.pkl", "other/5309_sample_hv_double_line_90kv.pkl")
        _seal(data, monkeypatch)
        expected = "duplicate episode 5309"
    elif problem == "missing":
        (data / table.LABELS).unlink()
        expected = table.LABELS
    elif problem == "membership":
        with ZipFile(data / table.ARCHIVE, "w") as archive:
            archive.write(tmp_path / "episode.pkl", "0_sample_hv_double_line_90kv.pkl")
        _seal(data, monkeypatch)
        expected = "episode membership differs"
    else:
        with (data / table.LABELS).open("ab") as labels:
            labels.write(b"\n")
        expected = "MD5 differs"
    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="1"):
        _build(data, work)
    assert expected in capsys.readouterr().err
    assert not (work / "input").exists()


@pytest.mark.parametrize("edit", ["channel order", "truncated", "shuffled", "incomplete", "waveform"])
def test_verify_rejects_bad_partition(release, tmp_path, capsys, edit):
    data, _ = release
    work = tmp_path / "work"
    raw = _build(data, work)
    if edit == "channel order":
        path = raw.with_suffix(".raw.meta.json")
        meta = json.loads(path.read_text())
        for field in ("channels", "feature_names"):
            meta[field][:6], meta[field][6:12] = meta[field][6:12], meta[field][:6]
        for i, channel in enumerate(meta["channels"]):
            channel["index"] = i
        path.write_text(json.dumps(meta))
        path = raw.with_suffix(".raw.manifest.json")
        manifest = json.loads(path.read_text())
        manifest["feature_hash"] = hashlib.sha256(
            "".join(name + "\n" for name in meta["feature_names"]).encode()
        ).hexdigest()
        path.write_text(json.dumps(manifest))
        expected = "channel order differs"
    elif edit == "truncated":
        with raw.open("r+b") as f:
            f.truncate(4)
        expected = "bytes"
    elif edit == "incomplete":
        raw.with_suffix(".raw.manifest.done").unlink()
        expected = "missing completion marker"
    elif edit == "waveform":
        with raw.open("r+b") as f:
            f.write(b"\x00\x00\x00\x00")
        expected = "raw_sha256"
    else:
        y_path = raw.with_name(raw.stem.replace("X_", "y_", 1) + ".parquet")
        labels = pd.read_parquet(y_path)
        labels.iloc[::-1].to_parquet(y_path)
        expected = "unique ordered"
    with pytest.raises(SystemExit, match="1"):
        table.main(["verify", "--work-dir", str(work)])
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("edit", ["order", "count", "row", "missing", "metric"])
def test_compare_archived_results(tmp_path, edit):
    reference, actual = tmp_path / "ref", tmp_path / "actual"
    reference.mkdir()
    actual.mkdir()
    archive = Path(__file__).resolve().parents[2] / "results" / "paper" / "impedance"
    for filename in table.RESULT_KEYS:
        expected = pd.read_csv(archive / filename)
        expected.to_csv(reference / filename, index=False)
        found = expected.iloc[::-1].copy()
        if filename == "aggregate_metrics.csv":
            if edit == "count":
                found.loc[0, "n"] -= 1
            elif edit == "row":
                found = found.iloc[1:]
            elif edit == "missing":
                found.loc[0, "mae"] = np.nan
            elif edit == "metric":
                found.loc[0, "mae"] += 0.001
        found.to_csv(actual / filename, index=False)
    if edit == "order":
        table.compare_results(actual, reference)
    else:
        with pytest.raises(ValueError, match="aggregate_metrics.csv"):
            table.compare_results(actual, reference)
