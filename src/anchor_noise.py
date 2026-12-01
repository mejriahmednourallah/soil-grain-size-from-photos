"""Interpolation under anchor error - why the smoother interpolant lost.

A three-anchor curve must be interpolated onto the eleven sieves. PCHIP is monotone and smooth and wins
clearly when the anchors are exact. Deployment never provides exact anchors, so each anchor is perturbed
before rebuilding: PCHIP inherits the error through its derivatives and the ordering inverts.

The absolute level is high because this reconstruction deliberately uses only three anchors. The comparison
between the two interpolants, not the level, is the result.

Run: python src/anchor_noise.py
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from common import D, emd, load

ANCH = [0, 3, 6]                      # 0.002, 0.063, 2 mm
XD = np.log10(np.r_[2e-4, D[ANCH], 200.0])


def build(anchors, method):
    y = np.r_[0.0, anchors, 100.0]
    if method == "linear":
        v = np.interp(np.log10(D), XD, y)
    else:
        v = PchipInterpolator(XD, y)(np.log10(D))
    return np.maximum.accumulate(np.clip(v, 0, 100))


def stress(Y, sig, rel, n=80, seed=0):
    rng = np.random.default_rng(seed)
    out = {"linear": [], "pchip": []}
    for y in Y:
        a0 = y[ANCH]
        for _ in range(n):
            a = np.sort(np.clip(a0 + rng.normal(0, sig, 3) + rng.normal(0, rel, 3) * a0, 0, 100))
            for m in out:
                out[m].append(emd(y, build(a, m)))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    train, _ = load()
    Y = train.values

    exact = {m: float(np.mean([emd(y, build(y[ANCH], m)) for y in Y])) for m in ("linear", "pchip")}
    print(f"{'anchor perturbation':<22}{'linear':>10}{'PCHIP':>10}   winner")
    print(f"{'exact':<22}{exact['linear']:>10.2f}{exact['pchip']:>10.2f}   "
          f"{min(exact, key=exact.get)}")

    crossover = None
    for sig, rel in ((2, 0.10), (4, 0.20), (6, 0.30)):
        d = stress(Y, sig, rel)
        win = min(d, key=d.get)
        label = f"+/-{sig} pt, +/-{int(rel * 100)}%"
        print(f"{label:<22}{d['linear']:>10.2f}{d['pchip']:>10.2f}   {win}")
        if crossover is None and win == "linear":
            crossover = label

    print(f"\ncrossover at {crossover or 'not reached'} - linear in log d is the deployable choice")
    return exact


if __name__ == "__main__":
    main()
