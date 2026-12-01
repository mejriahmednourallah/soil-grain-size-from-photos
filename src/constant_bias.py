"""Constant residual bias learned from the other soils.

The simplest correction that uses training information: the average error profile of the 25 other soils is
added to the curve of the held-out soil. It recovers about one EMD point over the uncorrected baseline.

Run: python src/constant_bias.py
"""
import numpy as np

from common import emd, fit_weibull, load, print_summary, proj, weibull_curve


def main():
    train, _ = load()
    Y = train.values

    params = [fit_weibull(y) for y in Y]
    fitted = np.array([weibull_curve(b, c) for b, c in params])
    resid = Y - fitted

    base = np.array([emd(Y[i], fitted[i]) for i in range(len(Y))])

    loo = []
    for i in range(len(Y)):
        other = np.arange(len(Y)) != i
        corrected = proj(fitted[i] + resid[other].mean(0))
        loo.append(emd(Y[i], corrected))
    loo = np.array(loo)

    print_summary("uncorrected weibull", base)
    print_summary("constant bias (LOO)", loo, reference=base.mean())

    print(f"bias vector: {np.round(resid.mean(0), 2).tolist()}")
    print(f"largest bias {resid.mean(0)[np.abs(resid.mean(0)).argmax()]:+.2f} points")
    return loo.mean()


if __name__ == "__main__":
    main()
