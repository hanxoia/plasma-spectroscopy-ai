"""Data audit, operating-condition groups and leakage checks."""

from io import BytesIO

import numpy as np
from sklearn.model_selection import GroupKFold

from .fetch import DATA, FILES, verify


def validate(x):
    if x.ndim != 2 or x.shape[1] != 51 or not len(x):
        raise ValueError("Expected one or more rows of 51 normalized optical channels")
    if not np.isfinite(x).all() or not np.allclose(x.max(axis=1), 1, atol=1e-5):
        raise ValueError("Each spectrum must be finite with peak intensity 1")


def read(key, folder=DATA):
    name, shape, _ = FILES[key]
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"{name} is missing. Run python -m src.fetch first.")
    content = path.read_bytes()
    verify(content, key)
    table = np.loadtxt(BytesIO(content), delimiter=",", ndmin=2)
    if table.shape != shape or not np.isfinite(table).all():
        raise ValueError(f"{name} must contain a finite {shape} matrix")
    validate(table[:, :51])
    if (table[:, 53:55] <= 0).any():
        raise ValueError(f"{name} has invalid temperature targets")
    return table


def unique_indices(table):
    """Keep the first occurrence of each 51-channel vector, ignoring its label."""
    keep = np.unique(table[:, :51], axis=0, return_index=True)[1]
    return np.sort(keep)


def unseen_indices(train, query):
    """Exclude exact input overlap regardless of substrate or fitted temperatures."""
    keys = set(map(tuple, train[:, :51]))
    return np.flatnonzero([tuple(x) not in keys for x in query[:, :51]])


def training(folder=DATA):
    raw = read("train", folder)
    keep = unique_indices(raw)
    return raw[keep], keep + 1


def evaluation(train, name, folder=DATA):
    raw = read(name, folder)
    keep = unseen_indices(train, raw)
    if len(unique_indices(raw)) != len(raw):
        raise ValueError(f"Unexpected duplicates within {name}")
    return raw[keep], keep + 1


def condition_keys(table):
    return table[:, [51, 52, 55]]


def conditions(table):
    return np.unique(condition_keys(table), axis=0, return_inverse=True)[1].ravel()


def folds(table):
    groups = conditions(table)
    for train, valid in GroupKFold(n_splits=5).split(table, groups=groups):
        if set(groups[train]).intersection(groups[valid]):
            raise RuntimeError("Operating condition leakage")
        if len(unseen_indices(table[train], table[valid])) != len(valid):
            raise RuntimeError("Spectrum leakage")
        yield train, valid
