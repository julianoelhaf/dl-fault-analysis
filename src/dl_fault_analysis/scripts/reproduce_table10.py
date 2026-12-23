"""Build and verify the Table 10 inputs from the PROTECT-90 v1.0.0 release."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from gridwaveforms import open_windows
from gridwaveforms.contract_check import validate_window_set
from gridwaveforms.create_windows import create_windows
from gridwaveforms.windows_helper import generate_paths
from hydra import compose, initialize_config_module

from dl_fault_analysis.data.line_parameters import load_line_parameters
from dl_fault_analysis.scripts.run_impedance_baseline import (
    ImpedanceConfig,
    run_impedance_baseline,
)

RELEASE_DOI = "10.5281/zenodo.21109169"
GRIDWAVEFORMS_REVISION = "0.3.0rc9"
PREVIOUS_REVISIONS = ("0.3.0rc8", "c20d6a3b56666690f7880e6a5a3c3097bc0349e3")
ARCHIVE = "hv_double_line_90kv_preprocessed_data.zip"
LABELS = "hv_double_line_90kv_labels.csv"
RELEASE_MD5 = {
    ARCHIVE: "7cf176f169299b825ba6a6be102edca8",
    LABELS: "5f015330f77ed53b76bd5db26e83c48d",
}
EPISODE_FILE = re.compile(r"(\d+)_sample_hv_double_line_90kv\.pkl")
EPISODES = 9022
# Total windows, windows containing onset, detection positives.
WINDOW_COUNTS = {
    10: (279682, 9022, 144352),
    20: (261638, 27066, 144352),
    30: (243594, 45110, 144352),
    40: (225550, 63154, 144352),
    50: (207506, 81198, 144352),
}
TERMINALS = (
    "Bus_1_Line_01_02A", "Bus_1_Line_01_02B", "Bus_2_Line_01_02A", "Bus_2_Line_01_02B",
    "Bus_2_Line_02_03A", "Bus_2_Line_02_03B", "Bus_3_Line_02_03A", "Bus_3_Line_02_03B",
)
CHANNEL_ORDER = tuple(
    f"{terminal}_{quantity}_L{phase}_{unit}"
    for terminal in TERMINALS
    for quantity, unit in (("cur", "A"), ("vol", "V"))
    for phase in (1, 2, 3)
)
FAULT_LINES = {
    "Line_1_2_a": "line_1_2_a",
    "Line_1_2_b": "line_1_2_b",
    "Line_2_3_a": "line_2_3_a",
    "Line_2_3_b": "line_2_3_b",
}
LABEL_COLUMNS = (
    "sample_id", "window_idx", "window_start_time", "status", "y_fault_present",
    "y_fault_line", "y_fault_location", "y_phase_A", "y_phase_B", "y_phase_C", "y_is_grounded",
)
RESULT_KEYS = {
    "aggregate_metrics.csv": ["protocol", "method"],
    "per_line.csv": ["line"],
    "sensitivity.csv": ["factor", "bucket"],
}


def _digests(path: Path, *, release_file: bool = False) -> dict[str, str]:
    hashes = {"sha256": hashlib.sha256()}
    if release_file:
        # Zenodo uses MD5 as a file checksum. Record a SHA-256 digest as well.
        hashes["md5"] = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            for digest in hashes.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in hashes.items()}


def _episode_ids(csv: Path) -> set[int]:
    labels = load_line_parameters(str(csv))
    ids = labels.index
    if not pd.api.types.is_integer_dtype(ids) or not ids.is_unique or ids.hasnans:
        raise ValueError(f"{csv}: expected unique integer sample_id values")
    if len(ids) != EPISODES:
        raise ValueError(f"{csv}: expected {EPISODES} episodes, found {len(ids)}")
    return set(ids)


def _check_membership(found: set[int], expected: set[int], source: Path) -> None:
    if found != expected:
        raise ValueError(
            f"{source}: episode membership differs from the CSV; "
            f"missing {sorted(expected - found)[:5]}, unexpected {sorted(found - expected)[:5]}"
        )


def _stage_release(data: Path, work: Path) -> Path:
    release = {}
    for filename, expected_md5 in RELEASE_MD5.items():
        digests = _digests(data / filename, release_file=True)
        if digests["md5"] != expected_md5:
            raise ValueError(f"{data / filename}: MD5 differs from the PROTECT-90 v1.0.0 release")
        release[filename] = digests

    staged = work / "input"
    if staged.exists():
        receipt = _check_staged_input(staged)
        if receipt["files"] != release:
            raise ValueError(f"{staged}: provenance differs from the supplied release files")
        recordings = staged / "preprocessed_data"
        hashes = receipt["episodes"]
        if {path.name for path in recordings.glob("*.pkl")} != set(hashes):
            raise ValueError(f"{recordings}: staged episode filenames differ from the release receipt")
        for filename, digest in hashes.items():
            path = recordings / filename
            if _digests(path)["sha256"] != digest:
                raise ValueError(f"{path}: staged episode differs from the release receipt")
        return staged

    ids = _episode_ids(data / LABELS)
    with TemporaryDirectory(prefix=".stage-", dir=work) as temporary:
        root = Path(temporary) / "input"
        recordings = root / "preprocessed_data"
        recordings.mkdir(parents=True)
        with ZipFile(data / ARCHIVE) as archive:
            members = {}
            for entry in archive.infolist():
                match = None if entry.is_dir() else EPISODE_FILE.fullmatch(Path(entry.filename).name)
                if match is None:
                    continue
                sid = int(match[1])
                if sid in members:
                    raise ValueError(f"{data / ARCHIVE}: duplicate episode {sid}")
                members[sid] = entry
            _check_membership(set(members), ids, data / ARCHIVE)
            hashes = {}
            for sid, entry in members.items():
                target = recordings / f"{sid}_sample_hv_double_line_90kv.pkl"
                digest = hashlib.sha256()
                with archive.open(entry) as source, target.open("xb") as dest:
                    while chunk := source.read(1024 * 1024):
                        dest.write(chunk)
                        digest.update(chunk)
                hashes[target.name] = digest.hexdigest()
        shutil.copyfile(data / LABELS, root / LABELS)
        receipt = {"files": release, "episodes": hashes}
        (root / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
        root.rename(staged)
    return staged


def _check_staged_input(staged: Path) -> dict:
    receipt = json.loads((staged / "release.json").read_text())
    release = receipt["files"]
    if any(release[name]["md5"] != md5 for name, md5 in RELEASE_MD5.items()):
        raise ValueError(f"{staged}: expected PROTECT-90 v1.0.0 provenance")
    if _digests(staged / LABELS)["sha256"] != release[LABELS]["sha256"]:
        raise ValueError(f"{staged / LABELS}: staged CSV differs from release receipt")
    return receipt


def _build_config(work: Path, width: int):
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        cfg = compose(
            config_name="main-config",
            overrides=[
                "dataset=protect90",
                "window_extraction.mode=sliding",
                "window_extraction.alignment=legacy",
                "window_extraction.period_of_interest=0.080",
                "window_extraction.step_length_seconds=0.005",
                "window_extraction.crop_boundary=recorded_timestamps",
                f"window_extraction.window_length={width / 1000}",
            ],
        )
    cfg.paths.benchmark_root = str(work)
    cfg.dataset.tmp_data_directory = str(work / "input")
    return cfg


def _check_line_parameters(labels: pd.DataFrame, csv: Path) -> None:
    params = load_line_parameters(str(csv))
    faults = labels.loc[labels["y_fault_present"].eq(1), ["sample_id", "y_fault_line"]]
    if not faults["y_fault_line"].isin(FAULT_LINES).all():
        raise ValueError("Fault-present rows contain an unknown faulted line")
    for line, group in faults.groupby("y_fault_line", observed=True):
        prefix = FAULT_LINES[line]
        columns = ["fault_resistance", *(f"{prefix}_{name}" for name in (
            "length", "rline", "xline", "rline0", "xline0",
        ))]
        rows = params.loc[group["sample_id"].unique(), columns]
        if not np.isfinite(rows.to_numpy(dtype=float)).all():
            raise ValueError(f"{csv}: nonfinite parameters for {line}")


def _partition_receipt(work: Path, width: int, raw: Path) -> dict:
    expected_n, expected_inception, expected_positive = WINDOW_COUNTS[width]
    manifest_path = raw.with_suffix(".raw.manifest.json")
    if not raw.with_suffix(".raw.manifest.done").is_file():
        raise ValueError(f"{raw}: missing completion marker")
    problems = validate_window_set(raw)
    if problems:
        raise ValueError(f"{raw}: {'; '.join(problems)}")
    manifest = json.loads(manifest_path.read_text())
    fingerprint = manifest["config_fingerprint"]
    expected = {
        "window_length": width / 1000,
        "step_length_seconds": 0.005,
        "sampling_frequency": 6400,
        "period_of_interest": 0.080,
        "crop_boundary": "recorded_timestamps",
    }
    for key, value in expected.items():
        if fingerprint.get(key) != value:
            raise ValueError(f"{manifest_path}: expected {key}={value}, got {fingerprint.get(key)}")
    windows = open_windows(raw)
    shape = (expected_n, round(width * 6.4), len(CHANNEL_ORDER))
    if windows.x.shape != shape or windows.x.dtype != np.dtype("float32"):
        raise ValueError(f"{raw}: expected {shape} float32, got {windows.x.shape} {windows.x.dtype}")
    if tuple(channel["name"] for channel in windows.channels) != CHANNEL_ORDER:
        raise ValueError(f"{raw}: channel order differs from the impedance locator's order")
    labels = windows.labels.loc[:, list(LABEL_COLUMNS)]
    inception = int(labels["status"].eq("fault_start").sum())
    positive = int(labels["y_fault_present"].sum())
    if (inception, positive) != (expected_inception, expected_positive):
        raise ValueError(
            f"{raw}: expected {(expected_inception, expected_positive)} inception/positive rows, "
            f"got {(inception, positive)}"
        )
    csv = work / "input" / LABELS
    _check_membership(set(labels["sample_id"]), _episode_ids(csv), raw)
    keys = labels.set_index(["sample_id", "window_idx"]).index
    if not keys.is_unique or not keys.is_monotonic_increasing:
        raise ValueError(f"{raw}: expected unique ordered (sample_id, window_idx) rows")
    groups = labels.groupby("sample_id", sort=False)
    if not labels["window_idx"].eq(groups.cumcount()).all():
        raise ValueError(f"{raw}: window_idx must start at zero and be consecutive per episode")
    steps = groups["window_start_time"].diff().dropna()
    if not np.isfinite(labels["window_start_time"]).all() or not np.allclose(
        steps, expected["step_length_seconds"], rtol=0, atol=1.1e-6
    ):
        raise ValueError(f"{raw}: window timestamps must advance by the recorded 5 ms stride")
    _check_line_parameters(labels, csv)
    return {
        "dataset_doi": RELEASE_DOI,
        "source_files": _check_staged_input(work / "input")["files"],
        "gridwaveforms_revision": GRIDWAVEFORMS_REVISION,
        "extraction": dict(expected, mode="sliding", alignment="legacy"),
        "shape": list(shape),
        "episodes": EPISODES,
        "fault_inception_windows": inception,
        "detection_positive_windows": positive,
        "raw_sha256": _digests(raw)["sha256"],
        "ordered_labels_sha256": hashlib.sha256(
            labels.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")
        ).hexdigest(),
    }


def _installed_revision() -> None:
    """Bind new receipts to the installed release."""
    installed = distribution("gridwaveforms").version
    if installed != GRIDWAVEFORMS_REVISION:
        raise ValueError(f"Expected GridWaveforms {GRIDWAVEFORMS_REVISION}, found {installed}")


def _receipt_path(raw: Path) -> Path:
    return raw.with_suffix(".raw.table10.json")


def _build(data: Path, work: Path, widths: list[int]) -> None:
    _stage_release(data, work)
    for width in widths:
        config = _build_config(work, width)
        raw = Path(generate_paths(config, create_directory=False)[0])
        receipt_path = _receipt_path(raw)
        if receipt_path.exists():
            _verify(work, width)
            continue
        create_windows(config)
        receipt = _partition_receipt(work, width, raw)
        receipt["environment"] = {
            "python": sys.version.split()[0],
            **{name: distribution(name).version for name in ("numpy", "pandas", "pyarrow")},
        }
        with TemporaryDirectory(prefix=".receipt-", dir=raw.parent) as temp:
            path = Path(temp) / receipt_path.name
            path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            path.replace(receipt_path)
        print(f"Built and verified {width} ms partition at {raw}")


def _verify(work: Path, width: int) -> Path:
    raw = Path(generate_paths(_build_config(work, width), create_directory=False)[0])
    path = _receipt_path(raw)
    if not path.is_file():
        raise ValueError(f"{path}: missing build receipt, run build first")
    receipt = json.loads(path.read_text())
    actual = _partition_receipt(work, width, raw)
    # Older receipts name their original producer. Verify the same files,
    # extraction geometry, counts, waveform digest and ordered label digest.
    if receipt.get("gridwaveforms_revision") in PREVIOUS_REVISIONS:
        actual["gridwaveforms_revision"] = receipt["gridwaveforms_revision"]
    for key, value in actual.items():
        if receipt.get(key) != value:
            raise ValueError(f"{path}: verification failed for {key}")
    print(f"Verified {width} ms partition at {raw}")
    return raw


def compare_results(actual: Path, reference: Path) -> None:
    """Match scientific result columns by key and report the first differing cell."""
    for name, keys in RESULT_KEYS.items():
        expected = pd.read_csv(reference / name).set_index(keys, verify_integrity=True).sort_index()
        got = pd.read_csv(actual / name).set_index(keys, verify_integrity=True).sort_index()
        if not got.index.equals(expected.index) or set(got.columns) != set(expected.columns):
            raise ValueError(f"{name}: result keys or columns differ from the archive")
        for column in expected:
            left, right = got[column], expected[column]
            if column == "n":
                matches = left.eq(right) | (left.isna() & right.isna())
            else:
                matches = np.isclose(left, right, rtol=1e-8, atol=1e-9, equal_nan=True)
            indices = np.flatnonzero(~np.asarray(matches))
            if indices.size:
                i = indices[0]
                raise ValueError(
                    f"{name} {got.index[i]!r} {column}: expected {right.iloc[i]}, got {left.iloc[i]}"
                )
    print("Table 10 aggregate, per-line, and sensitivity results match the archive")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "verify", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--work-dir", type=Path, required=True)
        if command in ("build", "verify"):
            sub.add_argument("--window-ms", type=int, choices=WINDOW_COUNTS, action="append")
        if command == "build":
            sub.add_argument("--data-dir", type=Path, required=True)
        if command == "run":
            sub.add_argument("--reference-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    work = args.work_dir.resolve()
    try:
        _installed_revision()
        if args.command == "build":
            if args.data_dir.resolve() == work:
                raise ValueError("Choose a work directory separate from the release download directory")
            work.mkdir(parents=True, exist_ok=True)
        if not work.is_dir():
            raise ValueError(f"{work}: work directory is missing, run build first")
        with FileLock(work / ".table10.lock", timeout=0):
            if args.command == "build":
                _build(args.data_dir.resolve(), work, list(dict.fromkeys(args.window_ms or [50])))
            elif args.command == "verify":
                for width in dict.fromkeys(args.window_ms or [50]):
                    _verify(work, width)
            else:
                raw = _verify(work, 50)
                output = work / "table10"
                if not all((args.reference_dir / name).is_file() for name in RESULT_KEYS):
                    raise ValueError(f"{args.reference_dir}: missing archived result CSVs")
                output.mkdir()
                run_impedance_baseline(ImpedanceConfig(
                    base_dir=str(raw.parent), stem=raw.stem, csv_path=str(work / "input" / LABELS),
                    out_dir=str(output),
                ))
                compare_results(output, args.reference_dir)
    except Timeout:
        parser.exit(1, f"Table 10 {args.command} failed: another command is using {work}\n")
    except (OSError, KeyError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"Table 10 {args.command} failed: {exc}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
