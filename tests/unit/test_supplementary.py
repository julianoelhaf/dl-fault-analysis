"""Only supplied constants and transforms, with no training."""
from hashlib import sha256

import numpy as np
import pytest

from dl_fault_analysis.data.supplementary import window_transform


def evidence(tmp_path, **overrides):
    path = tmp_path / "scale.npz"
    rows = np.array([3, 5, 6, 9])
    roles = ([0, 1], [2], [3])
    data = dict(mean=np.linspace(-2, 2, 96), scale=np.linspace(.7, 3, 96),
                rows=rows, train=roles[0], val=roles[1], test=roles[2])
    np.savez(path, **{**data, **overrides})
    return dict(stats_dtype="float64", archive=path, expected_sha256=sha256(path.read_bytes()).hexdigest(),
                rows=rows, episodes=[8, 8, 9, 10], roles=roles)


def test_paper_and_raw():
    x = np.arange(96, dtype=np.float32).reshape(48, 2).T
    x.flags.writeable = False
    raw = window_transform("raw", timesteps=2)(x)
    np.testing.assert_array_equal(x, raw)
    assert raw.flags.c_contiguous and raw.flags.writeable and not np.shares_memory(raw, x)
    scale = window_transform("mm", timesteps=2)
    np.testing.assert_array_equal(scale(x), (x / 95) * 2 - 1)
    np.testing.assert_array_equal(scale(np.ones_like(x)), np.zeros_like(x))
    with pytest.raises(ValueError):
        scale(x.T)


def test_std(tmp_path):
    settings = evidence(tmp_path)
    transform = window_transform("std", timesteps=2, **settings)
    x = np.arange(96, dtype=np.float32).reshape(2, 48)
    before = x.copy()
    centered = (x.ravel() - np.linspace(-2, 2, 96)).astype(np.float32)
    expected = (centered / np.linspace(.7, 3, 96)).astype(np.float32)
    np.testing.assert_array_equal(transform(x).ravel(), expected)
    settings["stats_dtype"] = "float32"
    result = window_transform("std", timesteps=2, **settings)(x)
    centered32 = x.ravel() - np.linspace(-2, 2, 96).astype(np.float32)
    expected32 = centered32 / np.linspace(.7, 3, 96).astype(np.float32)
    np.testing.assert_array_equal(result.ravel(), expected32)
    assert np.any(expected32 != expected)
    np.testing.assert_array_equal(x, before)
    with pytest.raises(ValueError):
        window_transform("raw", timesteps=2, **settings)


@pytest.mark.parametrize("change", [
    dict(test=[1]), dict(train=[1, 0]), dict(rows=[3, 5, 6, 10]),
    dict(scale=np.zeros(96)), dict(mean=np.ones(95)), dict(mean=np.full(96, np.nan)),
])
def test_bad_archive(tmp_path, change):
    with pytest.raises(ValueError):
        window_transform("std", timesteps=2, **evidence(tmp_path, **change))


def test_bad_evidence(tmp_path):
    settings = evidence(tmp_path)
    for change in (dict(episodes=[8, 8, 8, 10]), dict(expected_sha256="wrong"),
                   dict(stats_dtype=None), dict(rows=None), dict(roles=([0, 1], [3], [2]))):
        with pytest.raises(ValueError):
            window_transform("std", timesteps=2, **{**settings, **change})
