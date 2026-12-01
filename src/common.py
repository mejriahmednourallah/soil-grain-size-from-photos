"""Shared pieces: the sieve grid, the metric, and the Weibull fit.

Everything here is deliberately small. The point of the branches is to compare corrections under one
protocol, not to build a framework.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import weibull_min

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT                      # one copy of the data, at the repo root

COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
D = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200.0])

# Metric weights, one per interval. The sieve grid is geometrically spaced, so these come out almost
# identical (0.498-0.502 decades) and the metric is effectively 5x the mean absolute error.
WD = np.diff(np.log10(D))
assert WD.shape == (len(D) - 1,) and np.isclose(WD.sum(), 5.0)


def emd(measured, predicted):
    """Log-weighted Earth Mover's Distance; lower is better."""
    a, b = np.asarray(measured, float), np.asarray(predicted, float)
    assert a.shape == b.shape == (len(D),), (a.shape, b.shape)
    return float((np.abs(a - b)[: len(WD)] * WD).sum())


def proj(v):
    """Force a valid cumulative curve: clipped, monotone, ending at 100."""
    v = np.maximum.accumulate(np.clip(v, 0, 100))
    v[-1] = 100.0
    return v


def fit_weibull(y, x0=(1.0, 1.0)):
    """Fit 100 * WeibullCDF(d; c, scale=b) to a curve. Returns (b, c)."""
    s = least_squares(
        lambda p: 100 * weibull_min.cdf(D, p[1], scale=p[0]) - y,
        x0,
        bounds=([1e-4, 0.2], [1e4, 6.0]),
        max_nfev=3000,
    )
    return float(s.x[0]), float(s.x[1])


def weibull_curve(b, c):
    return proj(100 * weibull_min.cdf(D, c, scale=b))


def load():
    """26 labelled soils x 11 sieves, and the 10 test sample ids."""
    train = pd.read_csv(DATA / "Training_labels_plus2.csv").set_index("sample_id")[COLS].astype(float)
    sub = pd.read_csv(DATA / "sample_submission.csv")
    return train, list(sub.sample_id)


def print_summary(name, errors, reference=None):
    errors = np.asarray(errors, float)
    line = f"{name:<28} LOO {errors.mean():.3f}   worst {errors.max():.1f}"
    if reference is not None:
        line += f"   vs {reference:.3f} ({reference - errors.mean():+.3f})"
    print(line)
    return errors.mean()
