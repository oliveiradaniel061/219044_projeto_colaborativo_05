"""Outer / inner splitting schemes for hourly consumption of many houses.

Hourly readings of one house are strongly autocorrelated, so a random row
split would leak information. Three outer schemes are offered:

* ``house``          - GroupKFold over houses: the test houses are never seen in
                       training (a utility applying one model to new customers).
* ``temporal``       - each house's period is cut into ``n_blocks`` consecutive
                       blocks; fold b tests block b of every house using only
                       earlier blocks for training (forward chaining).
* ``house_temporal`` - both at once: unseen houses *and* a later period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def time_block(df: pd.DataFrame, n_blocks: int) -> np.ndarray:
    """Block index 0..n_blocks-1 of each row by its relative position in its house's period."""
    rank = df.groupby("house")["timestamp"].rank(method="first", pct=True).to_numpy()
    return np.minimum((rank * n_blocks).astype(int), n_blocks - 1)


def house_splits(df: pd.DataFrame, n_splits: int, seed: int):
    n_splits = min(n_splits, df["house"].nunique())
    cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(df, groups=df["house"]))


def temporal_splits(df: pd.DataFrame, n_blocks: int):
    block = time_block(df, n_blocks)
    return [(np.flatnonzero(block < b), np.flatnonzero(block == b)) for b in range(1, n_blocks)]


def house_temporal_splits(df: pd.DataFrame, n_splits: int, n_blocks: int, seed: int):
    """Test on unseen houses during the last ``n_blocks - 1`` blocks, train on the rest, earlier."""
    block = time_block(df, n_blocks)
    splits = []
    for tr_h, te_h in house_splits(df, n_splits, seed):
        tr_houses = np.zeros(len(df), bool)
        tr_houses[tr_h] = True
        cut = n_blocks // 2                     # train on first half, test on second half
        train = np.flatnonzero(tr_houses & (block < cut))
        test = np.flatnonzero(~tr_houses & (block >= cut))
        splits.append((train, test))
    return splits


def outer_splits(df: pd.DataFrame, scheme: str, n_splits: int = 5, n_blocks: int = 5,
                 seed: int = 42):
    if scheme == "house":
        return house_splits(df, n_splits, seed)
    if scheme == "temporal":
        return temporal_splits(df, n_blocks)
    if scheme == "house_temporal":
        return house_temporal_splits(df, n_splits, n_blocks, seed)
    raise ValueError("scheme must be 'house', 'temporal' or 'house_temporal'")


def inner_cv(n_splits: int, seed: int) -> GroupKFold:
    """Inner CV for the hyper-parameter search, always grouped by house."""
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
