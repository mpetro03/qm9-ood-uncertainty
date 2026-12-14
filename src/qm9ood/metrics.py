"""Point metrics, bootstrap CIs and (for the ensemble) uncertainty metrics.

All CIs are percentile bootstraps over test molecules. Differences between two
models, or between two splits, are reported with their own bootstrap CI:
* models on the same split  -> paired bootstrap (same resampled molecules)
* one model across splits   -> independent bootstraps of each test set
"""
from __future__ import annotations

import numpy as np
from scipy import stats

N_BOOT = 2000


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


METRICS = {"mae": mae, "rmse": rmse, "r2": r2}


def _boot_idx(n, n_boot, rng):
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(y, p, metric="mae", n_boot=N_BOOT, alpha=0.05, seed=0):
    """(point, lo, hi) for one model on one test set."""
    f = METRICS[metric] if isinstance(metric, str) else metric
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    boots = np.array([f(y[i], p[i]) for i in _boot_idx(len(y), n_boot, rng)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return f(y, p), float(lo), float(hi)


def paired_diff_ci(y, p_a, p_b, metric="mae", n_boot=N_BOOT, alpha=0.05,
                   seed=0):
    """metric(a) - metric(b) on the same molecules, paired resampling."""
    f = METRICS[metric] if isinstance(metric, str) else metric
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    boots = np.array([f(y[i], p_a[i]) - f(y[i], p_b[i])
                      for i in _boot_idx(len(y), n_boot, rng)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return f(y, p_a) - f(y, p_b), float(lo), float(hi)


def unpaired_diff_ci(y_a, p_a, y_b, p_b, metric="mae", n_boot=N_BOOT,
                     alpha=0.05, seed=0):
    """metric on test set A minus metric on test set B (e.g. OOD - random)."""
    f = METRICS[metric] if isinstance(metric, str) else metric
    y_a, p_a, y_b, p_b = map(np.asarray, (y_a, p_a, y_b, p_b))
    rng = np.random.default_rng(seed)
    ia = _boot_idx(len(y_a), n_boot, rng)
    ib = _boot_idx(len(y_b), n_boot, rng)
    boots = np.array([f(y_a[i], p_a[i]) - f(y_b[j], p_b[j])
                      for i, j in zip(ia, ib)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return f(y_a, p_a) - f(y_b, p_b), float(lo), float(hi)


# ---------------------------------------------------------- uncertainty (GNN)
def gaussian_nll(y, mu, sigma):
    sigma = np.maximum(np.asarray(sigma), 1e-8)
    z = (np.asarray(y) - np.asarray(mu)) / sigma
    return float(np.mean(0.5 * z ** 2 + np.log(sigma) + 0.5 * np.log(2 * np.pi)))


def coverage(y, mu, sigma, levels=(0.5, 0.8, 0.9, 0.95)):
    """Observed fraction inside the central Gaussian interval at each level."""
    y, mu, sigma = map(np.asarray, (y, mu, sigma))
    z = np.abs(y - mu) / np.maximum(sigma, 1e-8)
    return {lv: float(np.mean(z <= stats.norm.ppf(0.5 + lv / 2)))
            for lv in levels}


def miscalibration_area(y, mu, sigma, n_levels=99):
    """Mean |observed - expected| coverage over a grid of levels."""
    levels = np.linspace(0.01, 0.99, n_levels)
    cov = coverage(y, mu, sigma, levels)
    return float(np.mean([abs(cov[lv] - lv) for lv in levels]))


def error_uncertainty_spearman(y, mu, sigma):
    """Spearman rho between |error| and predicted std."""
    rho, _ = stats.spearmanr(np.abs(np.asarray(y) - np.asarray(mu)), sigma)
    return float(rho)


def retention_curve(y, mu, sigma, fracs=np.linspace(0.1, 1.0, 10)):
    """MAE on the most-confident fraction of molecules (lower is better).

    The oracle (sort by true |error|) and random orderings are the controls.
    """
    y, mu, sigma = map(np.asarray, (y, mu, sigma))
    err = np.abs(y - mu)
    order = np.argsort(sigma)
    oracle = np.argsort(err)
    out = []
    for f in fracs:
        k = max(1, int(round(f * len(y))))
        out.append(dict(frac=float(f), mae=float(err[order[:k]].mean()),
                        oracle=float(err[oracle[:k]].mean()),
                        random=float(err.mean())))
    return out
