"""Verify a wheel installation against the matching source tree, without fitting."""
import argparse
import hashlib
from importlib.metadata import distribution, version
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import sys

import yaml
from gridwaveforms.splits import load_reference_split

PACKAGE = "dl_fault_analysis"
ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_controls(folder, folds):
    import numpy as np
    from dl_fault_analysis.controls import Control, _SPLITS

    # Synthetic repetition checks the population contract, not waveform content.
    episodes = sorted({episode for fold in folds for episode in fold.test})
    receipts = {}
    for task, (name, expected) in _SPLITS.items():
        path = folder / (name + ".json")
        require(sha(path) == expected, f"Unexpected control assignment: {name}")
        for ms in (10, 50):
            count = 33 - ms // 5 if task == "FC" else ms // 5 - 1
            ids = np.repeat(episodes, count)
            control = Control(task, "std", ms, 0, folder)
            partitions = control.folds(ids)
            require(len(partitions) == 5, "Incomplete control folds")
            receipts[f"{task}-{ms}"] = {
                "file": path.name, "sha256_lf": expected,
                "role_counts": [[len(rows) for rows in fold] for fold in partitions],
            }
    return receipts


def verify(control_splits=None):
    dist = distribution(PACKAGE)
    installed = Path(dist.locate_file(PACKAGE)).resolve()
    spec = find_spec(PACKAGE)
    require(spec and {Path(p).resolve() for p in spec.submodule_search_locations or ()} == {installed},
            "Install the wheel in a clean environment without a source path override")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())
    require(dist.version == citation["version"], "Citation and installed release differ")
    require(version("gridwaveforms") == "0.3.0rc8", "Unexpected GridWaveforms version")
    source = ROOT / "src" / PACKAGE
    expected = {p.relative_to(source): p for p in source.rglob("*.py")}
    for path in (ROOT / "config").rglob("*.yaml"):
        expected[Path("benchmark_config") / path.relative_to(ROOT / "config")] = path
    actual = {p.relative_to(installed) for p in installed.rglob("*")
              if p.is_file() and p.suffix in {".json", ".yaml", ".py"}}
    require(actual == set(expected), f"Missing or unexpected files: {actual ^ set(expected)}")
    hashes = {}
    for rel, path in expected.items():
        hashes[rel.as_posix()] = sha(path)
        require(sha(installed / rel) == hashes[rel.as_posix()], f"Content mismatch: {rel}")
    folds = [load_reference_split("PROTECT-90", "v1", i) for i in range(5)]
    require(sum(len(f.test) for f in folds) == len(set().union(*(f.test for f in folds))) == 9022,
            "Expected one test assignment per episode")
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(installed / "benchmark_config")):
        for overrides in ([], ["+training.split_protocol=protect90-v1"]):
            config = compose(config_name="main-config", overrides=overrides)
            require(config.training.n_splits == 5, "Expected five folds")
            require(config.training.get("split_protocol", "legacy") ==
                    ("protect90-v1" if overrides else "legacy"), "Unexpected protocol")
    controls = check_controls(control_splits, folds) if control_splits else None
    return {"controls": controls, "package": PACKAGE, "version": dist.version, "python": platform.python_version(),
            "system": platform.system(), "machine": platform.machine(),
            "dependencies": {n: version(n) for n in ["gridwaveforms","numpy","pandas","pyarrow","scipy","scikit-learn","hydra-core","torch","wandb","filelock"]},
            "reference_split": "protect90-v1", "reference_folds": 5,
            "files_sha256_lf": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-splits", type=Path, help="ML archived split directory")
    args = parser.parse_args()
    json.dump(verify(args.control_splits), sys.stdout, indent=2, sort_keys=True)
    print()
