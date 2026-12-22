"""Paired cross-validation comparisons used by the analysis and notebook."""

import numpy as np
from scipy import stats


def nb_test(diff):
    """Return the mean, corrected t statistic, p-value, and 95% CI."""
    diff = np.asarray(diff, dtype=float)
    mean = diff.mean()
    standard_error = np.sqrt((1 / len(diff) + 1 / 4) * diff.var(ddof=1))
    if standard_error == 0:
        t = 0.0 if mean == 0 else np.copysign(np.inf, mean)
    else:
        t = mean / standard_error
    p = 2 * stats.t.sf(abs(t), len(diff) - 1)
    margin = stats.t.ppf(0.975, len(diff) - 1) * standard_error
    return mean, t, p, (mean - margin, mean + margin)


def holm(p_values):
    """Return Holm-adjusted p-values in the original order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = (len(order) - np.arange(len(order))) * p_values[order]
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(ranked))
    return adjusted
