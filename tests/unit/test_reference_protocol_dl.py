import numpy as np
import pytest

from dl_fault_analysis.utils.cv_utils import reference_folds


def test_reference_scope():
    for topology, n in (("other", 5), ("hv_double_line_90kv", 4)):
        with pytest.raises(ValueError):
            reference_folds([0], topology=topology, n_splits=n)


def test_reference_rows():
    import gridwaveforms.splits as api
    ref = api.load_reference_split("PROTECT-90", "v1", 0)
    ids = np.repeat(ref.test + ref.train + ref.val, 2)[::-1]
    settings = dict(topology="hv_double_line_90kv", n_splits=5)
    with pytest.raises(ValueError):
        reference_folds(ids[2:], **settings)
    for j, fold in enumerate(reference_folds(ids, **settings)):
        split = api.load_reference_split("PROTECT-90", "v1", j)
        for role, indices in zip(("train", "val", "test"), fold):
            np.testing.assert_array_equal(indices, np.flatnonzero(np.isin(ids, getattr(split, role))))
