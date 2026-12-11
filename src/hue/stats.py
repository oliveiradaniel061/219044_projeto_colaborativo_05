"""Statistics for cross-validated comparisons.

Fold scores are not independent (training sets overlap), so the naive t-test
is too optimistic. We use the corrected resampled t-test of Nadeau & Bengio
(2003), whose variance term is inflated by ``n_test / n_train``, and the same
correction for confidence intervals.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _corrected_se(diff: np.ndarray, n_train: float, n_test: float) -> float:
    k = len(diff)
    return float(np.sqrt((1 / k + n_test / n_train) * np.var(diff, ddof=1)))


def corrected_ci(scores, n_train: float, n_test: float, alpha: float = 0.05):
    scores = np.asarray(scores, dtype=float)
    k = len(scores)
    if k < 2:
        return np.nan, np.nan
    half = stats.t.ppf(1 - alpha / 2, k - 1) * _corrected_se(scores, n_train, n_test)
    return scores.mean() - half, scores.mean() + half


def corrected_ttest(a, b, n_train: float, n_test: float):
    """Two-sided corrected resampled t-test on paired fold scores a - b."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(diff)
    se = _corrected_se(diff, n_train, n_test)
    if k < 2 or se == 0:
        return np.nan, np.nan
    t = diff.mean() / se
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (NaN-safe)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out
