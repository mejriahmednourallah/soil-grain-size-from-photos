"""Baseline: one Weibull per soil, fitted to that soil's own curve.

This is the reference every correction on the other branches is measured against. It is also the honest
description of what the competition publishes: the reported seven numbers (4 fractions + 3 quantiles) are
generated from two Weibull parameters, so reproducing a curve means recovering (b, c), not 11 values.

Run: python src/baseline.py
"""
import numpy as np

from common import D, emd, fit_weibull, load, print_summary, weibull_curve


def main():
    train, _ = load()
    Y = train.values

    params = [fit_weibull(y) for y in Y]
    fitted = np.array([weibull_curve(b, c) for b, c in params])
    err = np.array([emd(y, p) for y, p in zip(Y, fitted)])

    print(f"soils {len(Y)}   sieves {len(D)}")
    print(f"b (scale): median {np.median([p[0] for p in params]):.3f}, "
          f"c (shape): median {np.median([p[1] for p in params]):.3f}")
    print_summary("weibull fit (in-sample)", err)

    # A two-parameter family cannot express a real grading curve exactly; that residual is the floor
    # every correction below is trying to remove.
    print(f"mean |residual| per sieve: {np.round(np.abs(Y - fitted).mean(0), 1).tolist()}")
    return err.mean()


if __name__ == "__main__":
    main()
