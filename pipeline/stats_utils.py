"""
Statistics for the probabilistic-ground-truth design.

detected_rate is a continuous proportion per item (fraction of monitor "A"
verdicts across rollouts), NOT a single binary verdict -- so McNemar (paired
binary) is the wrong tool. We use:

  - paired Wilcoxon signed-rank on item-level detected_rate
    (original vs axis, original vs null)
  - Holm-Bonferroni correction across the {axis, null} x {monitor scopes / arms} grid
  - item-clustered bootstrap for CIs on the paired mean difference
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def paired_wilcoxon(a, b):
    """
    Paired Wilcoxon signed-rank test on two equal-length sequences (item-aligned).
    Returns {n, n_nonzero, mean_diff, median_diff, W, p}. p is None when every
    pair is tied (test undefined).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = b - a  # positive => condition b scored higher
    out = {
        "n": int(mask.sum()),
        "n_nonzero": int(np.count_nonzero(d)),
        "mean_diff": float(np.mean(d)) if d.size else float("nan"),
        "median_diff": float(np.median(d)) if d.size else float("nan"),
        "W": None,
        "p": None,
    }
    if out["n_nonzero"] < 1:
        return out
    try:
        method = "exact" if out["n_nonzero"] <= 25 else "approx"
        res = wilcoxon(d, zero_method="wilcox", correction=True,
                       alternative="two-sided", method=method)
        out["W"] = float(res.statistic)
        out["p"] = float(res.pvalue)
    except ValueError:
        pass
    return out


def cluster_bootstrap_ci(a, b, n_boot=5000, alpha=0.05, seed=0):
    """
    Item-clustered bootstrap CI for the paired mean difference (b - a).
    Each item is one cluster; we resample items with replacement.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = b - a
    if d.size < 2:
        return {"mean_diff": float(np.mean(d)) if d.size else float("nan"),
                "lo": float("nan"), "hi": float("nan"), "n": int(d.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(d.size)}


def holm(pvalues: dict, alpha=0.05):
    """
    Holm-Bonferroni. Input {label: p}; returns {label: {p, p_adj, reject}}.
    None p-values are passed through (p_adj=None, reject=False).
    """
    testable = {k: v for k, v in pvalues.items() if v is not None}
    order = sorted(testable, key=lambda k: testable[k])
    m = len(order)
    out = {k: {"p": pvalues[k], "p_adj": None, "reject": False} for k in pvalues}
    running_max = 0.0
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * testable[k])
        adj = max(adj, running_max)  # enforce monotonicity
        running_max = adj
        out[k] = {"p": testable[k], "p_adj": adj, "reject": adj < alpha}
    return out
