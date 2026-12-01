"""Distance-shrunk kNN in the two-parameter space - the submitted model.

Why this and not something richer: the test input carries two effective degrees of freedom (the published
tool emits one scale b and one shape c), so a correction must be learned from a 2-D signal. Neighbours are
weighted by inverse distance and the whole correction is shrunk by how far the soil sits from the training
cloud, because the test shapes sit above the labelled median.

Run: python src/knn_2dof.py
"""
import numpy as np

from common import D, emd, fit_weibull, load, print_summary, proj, weibull_curve

K = 7


def main():
    train, _ = load()
    Y = train.values

    params = np.array([fit_weibull(y) for y in Y])
    fitted = np.array([weibull_curve(b, c) for b, c in params])
    resid = Y - fitted
    lparam = np.log(params)                      # log scale, shape

    base = np.array([emd(Y[i], fitted[i]) for i in range(len(Y))])

    loo, shrink = [], []
    for i in range(len(Y)):
        other = np.arange(len(Y)) != i
        d = np.linalg.norm(lparam[other] - lparam[i], axis=1)
        idx = np.argsort(d)[:K]
        w = 1.0 / (d[idx] + 1e-3)
        s = float(np.exp(-d[idx[-1]] / (np.percentile(d, 75) + 1e-6)))
        delta = s * (resid[other][idx] * w[:, None]).sum(0) / w.sum()
        loo.append(emd(Y[i], proj(fitted[i] + delta)))
        shrink.append(s)

    loo = np.array(loo)
    print_summary("uncorrected weibull", base)
    print_summary(f"kNN k={K}, distance-shrunk", loo, reference=base.mean())
    print(f"shrink factor: median {np.median(shrink):.2f}, min {min(shrink):.2f}, max {max(shrink):.2f}")

    # Per-sample prediction for the ten test soils would need the published (b, c) as input; see the
    # report notebook for that path, which is what produced submission_2dof_final.csv.
    print(f"sieves: {D.tolist()}")
    return loo.mean()


if __name__ == "__main__":
    main()
