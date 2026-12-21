"""Frozen PROTECT-90 preprocessing comparisons, separate from the paper defaults."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from dl_fault_analysis.validation.frozen import frozen_folds


# Rows follow InceptionTime, GRU and CNN-LSTM, respectively.
_MODELS = ("inceptiontime", "gru", "cnn_lstm")
_TARGETS = {"FC": "y_fault_class", "FLI": "y_fault_line", "FL": "y_fault_location"}
_RATES = {
    ("FLI", 10): ((.01, .001), (.01, .001), (.01, .0001)),
    ("FLI", 50): ((.001, .01), (.001, .01), (.001, .001)),
    ("FC", 10): ((.01, .001), (.001, .001), (.0001, .001)),
    ("FC", 50): ((.0001, .01), (.001, .0001), (.0001, .01)),
    ("FL", 10): ((.01, .01), (.01, .0001), (.001, .0001)),
    ("FL", 50): ((.001, .001), (.001, .0001), (.0001, .0001)),
}
_SPLITS = {
    "FC": ("episodes_07830fc0374a", "14abf7d38c0e0c25deb7b2623b9d537c2530daf6ae339baa246a2a0edbdf80bd"),
    "FLI": ("episodes_3ec281ed919c", "8dbec1a785f5509a3f2f352552cd3faf68d5be34bdc58e974b9ff9be4fc1083e"),
    "FL": ("episodes_db11baedc0f5", "368b83f51069fb6367fe073728f25810c016db103cc66e8b94339ac3b749c46d"),
}


@dataclass(frozen=True)
class Control:
    task: str
    mode: str
    ms: int
    fold: int
    split_dir: Path

    def folds(self, episodes):
        name, digest = _SPLITS[self.task]
        counts = np.unique(episodes, return_counts=True)[1]
        per_episode = (33 - self.ms // 5 if self.task == "FC" else self.ms // 5 - 1)
        if len(counts) != 9022 or not np.all(counts == per_episode):
            raise ValueError("Unexpected PROTECT-90 task population")
        return frozen_folds(self.split_dir / (name + ".json"), episodes, expected_sha256=digest)


def configure(config):
    """Select one fixed experiment, or leave a normal Hydra job untouched."""
    if "control" not in config:
        if any(str(key).startswith("control_") for key in config):
            raise ValueError("Missing control selection")
        return None
    profiles = {"N3": ("FLI", "raw"), "N3B": ("FLI", "std"),
                "N6-FC-mm": ("FC", "mm"), "N6-FC-std": ("FC", "std"),
                "N6-FL-mm": ("FL", "mm"), "N6-FL-std": ("FL", "std")}
    if config.control not in profiles:
        raise ValueError("Unknown supplementary control")
    task, mode = profiles[config.control]
    fold = config.get("control_fold")
    if type(fold) is not int or fold not in range(5) or not config.get("control_splits"):
        raise ValueError("Specify control_fold (0..4) and control_splits")
    win = config.window_extraction
    if (config.dataset.topology != "hv_double_line_90kv" or config.dataset.sampling_frequency != 6400
            or win.step_length_seconds != .005 or win.period_of_interest != .08
            or win.window_length not in (.01, .05)):
        raise ValueError("Expected 10 or 50 ms PROTECT-90 windows at 6.4 kHz and 5 ms stride")
    ms = round(1000 * win.window_length)
    suffix = "_regressor" if task == "FL" else "_classifier"
    names = [name + suffix for name in _MODELS]
    lr, wd = _RATES[task, ms][names.index(config.model.model_name)]
    training = config.training
    if (training.get("split_protocol", "legacy") != "legacy" or training.eval_only
            or config.tracking.use_wandb or config.seed != 42):
        raise ValueError("Controls require frozen roles, single-seed training and local tracking")
    training.target_label = _TARGETS[task]
    training.batch_size, training.epochs, training.patience = 256, 500, 15
    training.n_splits, training.split_seed, training.seeds = 5, 42, [42]
    training.tune_lr_wd = False
    training.learning_rate, training.weight_decay = lr, wd
    win.windows_local_dir = "PROTECT-90"
    OmegaConf.update(win, "crop_boundary", "recorded_timestamps", force_add=True)
    return Control(task, mode, ms, fold, Path(config.control_splits).resolve())


def standardize_block(block, mean, scale):
    """Match the float32 arithmetic of the archived sklearn 1.9.0 controls."""
    mean32 = np.asarray(mean, dtype=np.float32)
    scale32 = np.asarray(scale, dtype=np.float32)
    if (block.dtype != np.float32 or block.ndim != 2
            or mean32.shape != (block.shape[1],) or scale32.shape != mean32.shape
            or not np.isfinite(mean32).all() or not np.isfinite(scale32).all()
            or np.any(scale32 <= 0)):
        raise ValueError("Invalid float32 standardization inputs")
    block -= mean32
    block /= scale32


def prepare_inputs(control, config, directory, x, features, rows, episodes, roles):
    """Reproduce the archived float32 layout and column-block ordering."""
    directory = Path(directory)
    rows = np.arange(len(episodes)) if rows is None else np.asarray(rows)
    if x.shape[1] != control.ms * 64 // 10 or (x.shape[2] if features is None else len(features)) != 48:
        raise ValueError("Expected all 48 ordered channels")
    if len(rows) != len(episodes) or len(np.unique(rows)) != len(rows):
        raise ValueError("Invalid task rows")
    receipt = dict(profile=config.control, mode=control.mode, fold=control.fold,
                   split_sha256=_SPLITS[control.task][1],
                   versions={p: version(p) for p in ("scikit-learn", "numpy", "torch", "gridwaveforms")})
    if control.mode == "std":
        from sklearn.preprocessing import StandardScaler

        train, val, test = roles
        data = np.empty((len(rows), x.shape[1], 48), dtype=np.float32)
        for start in range(0, len(rows), 256):
            block = x[rows[start:start+256]]
            data[start:start+len(block)] = block if features is None else block[:, :, features]
        flat = data.reshape(len(rows), -1)
        means, scales = [], []
        for start in range(0, flat.shape[1], 512):
            part = flat[:, start:start+512]
            scaler = StandardScaler(copy=False).fit(part[train])
            means.append(scaler.mean_)
            scales.append(scaler.scale_)
            standardize_block(part, scaler.mean_, scaler.scale_)
            if not np.isfinite(part).all():
                raise ValueError("Nonfinite standardized feature")
        path = directory / "scale.npz"
        np.savez(path, mean=np.concatenate(means), scale=np.concatenate(scales),
                 train=train, val=val, test=test, rows=rows)
        receipt["stats_dtype"] = "float32"
        receipt["scale_sha256"] = sha256(path.read_bytes()).hexdigest()
        x, features, rows = data, None, None
    OmegaConf.save(config, directory / "control.yaml", resolve=True)
    (directory / "control.json").write_text(json.dumps(receipt, indent=2))
    return x, features, rows

def finish(control, config, directory, labels, targets, roles):
    """Emit the report receipt only after validating the saved predictions."""
    from dl_fault_analysis.data.window_io import generate_paths
    from dl_fault_analysis.validation.windows import audit_windows

    folder = Path(directory)
    reference = {name: np.unique(labels.sample_id.to_numpy()[idx]).tolist()
                 for name, idx in zip(("train_groups", "val_groups", "test_groups"), roles)}
    expected = targets.astype(float) * 100 if control.task == "FL" else targets
    record = audit_windows(folder, task=control.task, fold=control.fold, reference=reference,
                           labels=labels, targets=expected)
    record.update(ms=control.ms, mode=control.mode, model=config.model.model_name,
                  failed=[], missing=[], label_hash=sha256(Path(generate_paths(config)[1]).read_bytes()).hexdigest())
    package = Path(__file__).parent
    files = {"config": folder / "control.yaml", "metadata": folder / "control.json",
             "runner": package / "scripts/run_dl_experiment.py", "data": package / "data/data_utils.py",
             "controls": Path(__file__)}
    if control.mode == "std":
        files["scale"] = folder / "scale.npz"
    record["hashes"].update({key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()})
    with (folder / "verified.json").open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
