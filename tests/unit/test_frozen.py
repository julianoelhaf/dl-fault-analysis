"""No training or model initialization required."""
from hashlib import sha256
import json

import numpy as np
import pytest

from dl_fault_analysis.validation.frozen import check_test_windows, frozen_folds


def example():
    return {str(i): dict(train_groups=[(i+j) % 5 for j in (2, 3, 4)],
                         val_groups=[(i+1) % 5], test_groups=[i]) for i in range(5)}


def test_order_and_digest(tmp_path):
    path = tmp_path / "roles.json"
    data = json.dumps(example()).encode()
    path.write_bytes(data)
    ids = np.array([4, 3, 2, 1, 0, 3, 0])
    digest = sha256(data).hexdigest()
    folds = frozen_folds(path, ids, expected_sha256=digest)
    assert [a.tolist() for a in folds[0]] == [[0, 1, 2, 5], [3], [4, 6]]
    with pytest.raises(ValueError, match="population"):
        frozen_folds(path, ids[1:], expected_sha256=digest)
    path.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="checksum"):
        frozen_folds(path, ids, expected_sha256=digest)


@pytest.mark.parametrize("defect", ["overlap", "repeated", "missing", "boolean", "duplicate_key"])
def test_invalid(tmp_path, defect):
    folds = example()
    if defect == "overlap":
        folds["0"]["train_groups"].append(1)
    elif defect == "repeated":
        folds["4"] = folds["0"]
    elif defect == "missing":
        del folds["3"]
    elif defect == "boolean":
        folds["0"]["val_groups"] = [True]
    data = json.dumps(folds).encode()
    if defect == "duplicate_key":
        data = b'{"0": {},' + data[1:]
    path = tmp_path / "roles.json"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        frozen_folds(path, np.arange(5), expected_sha256=sha256(data).hexdigest())


def test_paired_rows():
    check_test_windows([5, 6], [1, 2], [5, 6], [1, 2])
    for rows, labels in [([6, 5], [2, 1]), ([5, 6], [2, 1]), ([5, 5], [1, 2]),
                         ([5, 6], [1, np.nan]), ([5.0, 6.0], [1, 2])]:
        with pytest.raises(ValueError):
            check_test_windows(rows, labels, [5, 6], [1, 2])
