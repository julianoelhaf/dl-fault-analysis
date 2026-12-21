"""Validate archived episode assignments for supplementary paired comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = value
    return result


def frozen_folds(path, sample_ids, *, expected_sha256):
    """Return five train/val/test index triples in the supplied task row order.

    The caller selects the task population before import. The expected digest
    must come from an independent manifest for the intended comparison.
    """
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Frozen split checksum mismatch")
    folds = json.loads(raw, object_pairs_hook=_unique_keys)
    if not isinstance(folds, dict) or set(folds) != set("01234"):
        raise ValueError("Expected five numbered folds")
    ids = np.asarray(sample_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected one integer sample ID per window")
    universe = set(np.unique(ids).tolist())
    held_out = set()
    roles = ("train_groups", "val_groups", "test_groups")
    result = []
    for j in range(5):
        fold = folds[str(j)]
        if not isinstance(fold, dict) or set(fold) != set(roles):
            raise ValueError(f"Invalid roles in fold {j}")
        assigned = set()
        indices = []
        for role in roles:
            group = fold[role]
            if not isinstance(group, list) or not group or any(type(x) is not int for x in group):
                raise ValueError(f"Invalid {role} in fold {j}")
            if len(set(group)) != len(group) or assigned.intersection(group):
                raise ValueError(f"Repeated episode in fold {j}")
            assigned.update(group)
            indices.append(np.flatnonzero(np.isin(ids, group)))
        if assigned != universe:
            raise ValueError(f"Episode population mismatch in fold {j}")
        if held_out.intersection(fold["test_groups"]):
            raise ValueError("Repeated test episode across folds")
        held_out.update(fold["test_groups"])
        result.append(tuple(indices))
    if held_out != universe:
        raise ValueError("Incomplete test coverage")
    return result


def check_test_windows(actual_rows, actual_labels, expected_rows, expected_labels):
    """Require identical ordered global row IDs and targets on the same label file."""
    for rows, labels in ((actual_rows, actual_labels), (expected_rows, expected_labels)):
        rows, labels = np.asarray(rows), np.asarray(labels)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or np.any(rows < 0) or np.unique(rows).size != rows.size):
            raise ValueError("Invalid or repeated global window indices")
        if labels.shape != rows.shape or labels.dtype.kind not in "iuf" or not np.isfinite(labels).all():
            raise ValueError("Expected one finite numeric target per window")
    if not np.array_equal(actual_rows, expected_rows):
        raise ValueError("Different test windows or row order")
    if not np.array_equal(actual_labels, expected_labels):
        raise ValueError("Different test labels")
