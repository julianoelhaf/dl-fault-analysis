"""Replay supplementary window transforms without changing the paper dataset."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from .data_utils import scale_sample_to_minus1_1


def _indices(values, name):
    values = np.asarray(values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.unique(values).size != values.size):
        raise ValueError(f"Invalid or duplicate indices in {name}")
    return values


def _statistics(path, digest, rows, episodes, roles, size):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Scaler checksum mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if sorted(data.files) != ["mean", "rows", "scale", "test", "train", "val"]:
            raise ValueError("Unexpected scaler archive fields")
        rows = _indices(rows, "rows")
        if not np.array_equal(rows, _indices(data["rows"], "archive rows")):
            raise ValueError("Different global window indices")
        episodes = np.asarray(episodes)
        if episodes.shape != rows.shape or episodes.dtype.kind not in "iu":
            raise ValueError("Expected one integer episode ID per task row")
        if len(roles) != 3:
            raise ValueError("Expected training, validation and test indices")
        used = set()
        count = 0
        for key, expected in zip(("train", "val", "test"), roles):
            indices = _indices(data[key], key)
            if indices.max() >= rows.size or not np.array_equal(indices, _indices(expected, key)):
                raise ValueError(f"Unexpected {key} indices")
            group = set(np.unique(episodes[indices]).tolist())
            if used.intersection(group):
                raise ValueError("Episode leakage between roles")
            used.update(group)
            count += indices.size
        if count != rows.size:
            raise ValueError("Incomplete task population")
        mean, scale = data["mean"], data["scale"]
        for vector in (mean, scale):
            if vector.shape != (size,) or vector.dtype != np.float64 or not np.isfinite(vector).all():
                raise ValueError("Invalid feature statistics")
        if np.any(scale <= 0):
            raise ValueError("Expected positive feature scales")
        return mean, scale


def window_transform(mode, *, timesteps, archive=None, expected_sha256=None,
                     rows=None, episodes=None, roles=None, stats_dtype=None):
    """Build a single-window transform for the 48-channel supplementary controls.

    For std, supply the saved NPZ and independent fold evidence. Rows are global
    window indices. Episodes and the three role arrays use task-local indexing.
    Statistics are ordered by time first, channel second. No statistics are
    estimated here. Select float32 or float64 for the arithmetic operands
    according to the source StandardScaler implementation. Role checks cannot prove how the archive was produced.
    """
    if type(timesteps) is not int or timesteps <= 0:
        raise ValueError("Expected a positive window length in samples")
    evidence = (archive, expected_sha256, rows, episodes, roles)
    if mode == "std":
        if any(value is None for value in evidence):
            raise ValueError("Standardization requires archived statistics and fold evidence")
        if stats_dtype not in ("float32", "float64"):
            raise ValueError("Specify the archived statistics operand dtype")
        mean, scale = _statistics(*evidence, timesteps * 48)
        mean, scale = mean.astype(stats_dtype), scale.astype(stats_dtype)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid statistics after conversion")
    elif stats_dtype is not None or mode not in ("raw", "mm") or any(value is not None for value in evidence):
        raise ValueError("Use raw or mm without scaler evidence, or std with evidence")

    def transform(window):
        x = np.asarray(window)
        if x.shape != (timesteps, 48) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("Expected a finite time-by-channel window")
        if mode == "mm":
            result = scale_sample_to_minus1_1(x if x.dtype.kind == "f" else x.astype(np.float32))
        else:
            result = np.array(x, dtype=np.float32, order="C", copy=True)
            if mode == "std":
                # Preserve the intermediate float32 rounding of the archived transform.
                flat = result.reshape(-1)
                flat -= mean
                flat /= scale
        if not np.isfinite(result).all():
            raise ValueError("Non-finite transformed window")
        return result

    return transform
