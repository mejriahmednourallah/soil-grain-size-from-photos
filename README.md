# Soil grain size from photos

Code for the Kaggle competition [**Predicting Soil Grain-Size Distributions from Images**](https://www.kaggle.com/competitions/soil-grain-size-from-photos).

Predict a cumulative grain-size distribution — 11 cumulative percentages at fixed sieve diameters from
0.002 mm to 200 mm — for each test soil, from tray photographs.

**Result:** private score **11.64900**, rank **31 of 1,071** (best public 9.84632, rank 67). The top-30
cutoff was 11.55732; this entry missed it by 0.092.

---

## The finding that governs everything here

The published reference implementation exposes **four sieve fractions and three characteristic diameters**
per soil. Seven numbers look like seven independent measurements. They are not.

Fit a two-parameter Weibull to a curve's own three quantiles and ask it to reproduce the four fractions:

| Curve source | Mean disagreement | Max |
|---|---|---|
| 26 measured laboratory curves | **5.01 points** | 29.1 |
| The published tool's reported values | **0.02 points** | 0.09 |

The reported values agree with their own two-parameter model to two decimal places. That is only possible
if all seven numbers were generated from one scale `b` and one shape `c`.

**Consequence:** the information available at test time is two-dimensional. A correction validated against
seven anchors is being scored on information the test set never contains. This single fact separates the
4.78 CV that looks achievable from the 5.53 CV that actually is.

---

## Branches

Each branch is a self-contained, runnable approach. All are scored the same way: leave-one-out EMD over the
26 labelled soils, with the correction fitted inside the fold.

| Branch | Approach | LOO | Δ vs baseline |
|---|---|---|---|
| `main` | Weibull fit per soil (reference) | 8.006 | — |
| `constant-bias` | Mean residual of the other 25 soils | 7.064 | −0.94 |
| `knn-2dof` | Distance-shrunk kNN in (log b, log c), k=7 — **submitted** | 5.533 | −2.47 |
| `anchor-noise` | Interpolation under anchor error (PCHIP vs linear) | — | diagnostic |

```bash
git checkout knn-2dof
PYTHONPATH=src python src/knn_2dof.py
```

## Metric

An Earth Mover's Distance over the cumulative curves, weighted by each interval's width in decades:

```python
W  = np.diff(np.log10(D))   # 0.498-0.502 decades per interval; total span 5.000
EMD = (np.abs(measured - predicted)[:10] * W).sum()
```

Because the sieve grid is geometrically spaced, the weights come out almost identical: the metric is
effectively **5× the mean absolute error** across the eleven classes. It is not coarse-tail-dominated, a
claim this repository previously got wrong and the code now prints.

## Data

`Training_labels_plus2.csv` — 26 soils × 11 sieves.

- 24 soils from the competition
- 2 soils (H031, H693) recovered from Zenodo record [14725633](https://zenodo.org/records/14725633)

`sample_submission.csv` — the 10 test sample ids.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python src/baseline.py
```

Each script prints its LOO figure and the intermediate numbers quoted in its docstring.

## What did not work

Recorded because negative results cost more time than the positive one, and are easier to repeat by
accident:

| Direction | Result | Why it failed |
|---|---|---|
| Per-sieve blend weights (11 free) | CV 4.97 | assumes 11 anchors that do not exist at test time |
| PCHIP through anchors | 7.41 at ±6pt/30% | inherits anchor error through its derivatives |
| Logit-PCA projection, k=2 | 11.08 | a 2-D subspace cannot hold an anchored curve |
| 3-component mixture | 10.39 | more parameters than the data can identify |
| External sand corpus as prior | 2.41–3.00 vs 1.70 | different sands; domain shift |
| CNN output as a third source | 5.21 vs 4.97 | no signal beyond the anchor model |
| Median / trimmed aggregation | 6.21 vs 5.53 | L1-optimal in theory, worse in practice |

## Reference

Soranzo et al., *GRAI3: generalizable soil particle size distribution from smartphone images*,
Computers and Geotechnics 199 (2026) 108362.
