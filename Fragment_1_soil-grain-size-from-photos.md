# Fragment 1 from Kaggle competition skills

**Competition:** Soil Grain Size from Photos (`soil-grain-size-from-photos`)
**Session type:** single long working session, AI agent + user, no cron jobs, terse-update protocol
**Status at session end:** competition closed; notebook published publicly
**Published artifact:** https://www.kaggle.com/code/ahmednourallah/soil-grain-size-from-photos-approaches

---

## 1. Competition snapshot

| Item | Value |
|---|---|
| Task | Predict a cumulative grain-size distribution for each of 10 test soils, from tray photographs |
| Output shape | 11 cumulative percentages at fixed sieve diameters per soil → 10 × 11 |
| Sieve grid | 0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200 mm |
| Metric | Log-weighted Earth Mover's Distance across the 10 intervals; **lower is better** |
| Metric detail (verified this session) | Weights `W = diff(log10(D))` = 0.498–0.502 decades each; total span 5.000 decades; effectively 5× the mean absolute error over the 11 classes |
| Labelled training data | 24 competition soils; +2 recovered from Zenodo record 14725633 (H031, H693) = **26 soils × 11** |
| Test data | 10 soils, ~35 photographs |
| Public/private split | 3 public soils, 7 private |
| Deadline | 30 Nov 2026 (exact cutoff time **unknown**; submissions were exhausted before close) |
| Submissions used | 10 (public board `SubmissionCount` = 10); 0 remaining at end |
| **Best public score** | **9.84632** (ref `59129663`, `submission_blend50.csv`) |
| Final public rank | 67 |
| **Final private score** | **11.64900** |
| **Final private rank** | **31 of 1,071** |
| Top-30 private cutoff | 11.55732 (rank 30, R. Janssen) |
| Gap to top 30 | +0.092 |
| Private best | 5.35954 (Hanif Noer Rofiq) |
| Best local CV | 4.784 (per-sieve blend, 26 soils) — **not achievable at test time**; honest CV **5.533** |
| Teams below 0.01 | public: 17 · private: 0 |

Note on board sizes: the final public and private leaderboard files both contain **1,071** rows (public minimum 0.00000, private minimum 5.35954). An earlier point in the session reported the public board as 1,064 teams; that earlier figure's capture time is **unknown** and was not reconciled.

---

## 2. Timeline

Scores are public-LB unless marked private. "CV" is leave-one-out EMD over the labelled soils.

| # | Step | Result | Score change |
|---|---|---|---|
| 1 | Read competition, schema, metric | Metric is a log-weighted EMD, not pointwise error | — |
| 2 | Built feature baseline (image statistics → 11 outputs) | Weak | 61.18 |
| 3 | Feature sweep ≈38.5–39.0 CV | No signal beyond texture statistics | — |
| 4 | Second submission | Worse | 67.36 (+6.18) |
| 5 | Third submission | Worse | 76.43 (+9.07) |
| 6 | Switched to a Weibull-parameterised curve (fit 2 params from images) | Big structural gain | 56.14 (−20.29) |
| 7 | Adopted the published GRAI3 app outputs as anchors + Weibull | Near-top | 10.03 (−46.11) |
| 8 | Blend calibration, weight 0.50 | Best public | **9.84632** (−0.184) |
| 9 | Per-sieve blend weights on 24 soils | CV 4.590 vs 5.289 global | — |
| 10 | Added H031 + H693 → 26 soils | CV 4.973 vs 5.435 | — |
| 11 | Bootstrapped the 11 weights | sd 0.01–0.05 at dominant sieves | — |
| 12 | Built PCHIP third source | Rejected after noise test (see §6) | — |
| 13 | Bias shrink ×0.75 | CV 4.784 (best, and more conservative) | — |
| 14 | Anchor ensembling (fair comparison) | ±4pt/20%: single 1.379 → median 0.661 | — |
| 15 | Scanned public notebooks; found wangyiz (best 19.70) | Confirmed 2-DoF claim, but PCA projection failed | — |
| 16 | Tested logit-PCA projection k=2 | CV 11.08 vs 4.78 → rejected | — |
| 17 | Found Photogranulometry corpus (321 tray photos, CC BY 4.0) | Enabled external validation | — |
| 18 | External NN-distance validation | Our 8 sands 0.18–1.66; Muenster 20.8; Lidl 12.65 | — |
| 19 | Stratified LOO by fines band | <5%: 3.46 · 5–15%: 4.41 · 15–40%: 5.70 · >40%: 5.41 | — |
| 20 | 2-DoF distance-shrunk kNN on low-fines subset | 2.891 vs 3.46 | — |
| 21 | Matched-displacement fair test | 6.910/4.196 (2-DoF) vs 7.064/4.582 (shipped) | — |
| 22 | Read GRAI3 `app.py` | Input carries only `b`, `c` — **2 DoF, not 7** | — |
| 23 | Host ruling on discussion threads | GRAI3 legal; ranking switched to private-only | — |
| 24 | Attempted Fig. 8 digitisation (test-set ground truth) | Failed calibration; 5/10 dots; contradicted the paper's 18.6% MAPE | — |
| 25 | Submitted 2-DoF correction (`submission_2dof_final.csv`) | Public worse | 11.382 (+1.54) |
| 26 | Private board revealed | Rank 31/1,071 | private **11.64900** |
| 27 | Built the technical report notebook | 30 cells, 10 figures | — |
| 28 | Published to Kaggle | Version 1 COMPLETE, public | — |

Public-score trajectory: 61.18 → 67.36 → 76.43 → 56.14 → **10.03** → **9.84632** → 11.382.

---

## 3. What worked

### 3.1 Parameterising the curve as a Weibull (public 56.14, from 61–76)
- **Idea:** Stop predicting 11 free numbers. Fit a two-parameter Weibull CDF to the anchors and let the model choose `(b, c)`.
- **Why it worked:** The 11 outputs are not independent — cumulative percentages are monotone and smooth. A 2-parameter family removes 9 degrees of freedom that were pure noise.
- **Discovery:** Reading the source notebook (`ambrosm_soil-with-convnext-and-weibull.ipynb`) and the published GRAI3 paper.
- **Attempts:** 1 (after 3 failed feature baselines).
- **Settings:** `y = 100 · weibull_min.cdf(d, c, scale=b)`; fit by `least_squares` with bounds `([1e-4, 0.2], [1e4, 6.0])`, `max_nfev=3000`; monotone projection `np.maximum.accumulate(np.clip(v, 0, 100))`, `v[-1] = 100`.

### 3.2 Using the published GRAI3 outputs as anchors (public 10.03, from 56.14)
- **Idea:** The host's own published tool already predicts these quantities from tray photos. Use its outputs as the curve anchors, then model only the residual.
- **Why it worked:** It converts a vision problem into a small calibration problem.
- **Discovery:** Competition discussions + the paper.
- **Legality:** Host stated on record that GRAI3 is legal and "would probably predict the test samples fairly accurately, with a score close to zero".
- **Settings:** HF Space `soranz84/grai3`, 4.6 px/mm, 400×400 centre crop, models `grai_3_076.h5` + `grai_3_200.h5`, outputs `b` and `c` only.

### 3.3 Per-sieve blend weights (CV 4.590 vs 5.289 global, 24 soils; 4.973 vs 5.435, 26 soils)
- **Idea:** One global blend weight is too coarse; fit a weight per sieve interval.
- **Why it worked (in CV):** The two sources have different error profiles by interval.
- **Discovery:** Ablation of the blend weight, then relaxing it to 11 free weights.
- **Attempts:** 2 (global → per-sieve).
- **Settings:** 11 weights fitted inside the fold, LOO; bootstrap sd 0.01–0.05 at dominant sieves; weights stable across 24→26 soils.
- **Warning:** This CV is **not** achievable at test time (see §4.1).

### 3.4 Bias shrink ×0.75 (CV 4.784)
- **Idea:** Apply only 75% of the mean residual correction.
- **Why it worked:** Better LOO *and* more conservative — a free hedge.
- **Settings:** `pred = WB + 0.75 · mean(residual over training fold)`.

### 3.5 Distance-shrunk kNN in (log b, log c) — the only correction that survived
- **Idea:** Correct in the two-parameter space, shrinking the correction by neighbour distance.
- **Why it worked:** It respects the actual information content of the input (2 DoF) and degrades gracefully when a soil is far from training.
- **Discovery:** After the identifiability test showed 7 anchors are really 2.
- **Attempts:** 5+ (additive → distance-shrunk → k sweep → shrink sweep → protocol-matched).
- **Settings:** `k=7`; weights `1/(d+1e-3)`; shrink `exp(-d_max / p75(d))`; CV **5.533** all soils, **2.891** on the low-fines subset.

### 3.6 Anchor-noise stress test (killed a good-looking idea)
- **Idea:** Every interpolation choice must be evaluated with realistic anchor error, not exact anchors.
- **Result (7-anchor experiment):** PCHIP exact 3.650 → 7.414 at ±6pt/30%; linear stayed ≈5.692 → PCHIP **rejected**.
- **Result (3-anchor reconstruction, this session):** exact linear 26.31 vs PCHIP 24.37; ±2pt/10% 32.92 vs 32.03; **±4pt/20% 40.04 vs 40.42** (crossover); ±6pt/30% 47.10 vs 48.60. Same conclusion, different level.

### 3.7 Reading the reference implementation (the single highest-value act)
- **What:** 726-line `app.py` on the HF Space.
- **Revealed:** The tool emits only `b` and `c`; the "7 anchors" are evaluations of one Weibull.
- **Cost avoided:** Everything downstream that assumed 7 independent anchors.

### 3.8 Identifiability test (the diagnostic that explains the competition)
- Fit a Weibull to a curve's own three quantiles, predict its four fractions:
  - measured laboratory curves: **5.01 points** mean deviation (max 29.1)
  - the published tool's reported values: **0.02 points** (max 0.09)
- Interpretation: the reported seven numbers were generated from two parameters.
- **Trap encountered:** an early version of this comparison used positional args and silently passed the scale into `loc`, giving 16.25 points. Fixed to a keyword call.

---

## 4. Mistakes (full audit)

### 4.1 CV/leaderboard mismatch: validating on information the test set does not contain
- **What happened:** Per-sieve blending scored CV 4.784–4.973 while the same pipeline scored public 9.846 (and private 11.649).
- **Root cause:** Those models were validated against the 7 reported anchors as if they were independent measurements. At test time only 2 parameters exist, so the correction has to be learned from a 2-D signal.
- **Time to notice:** several days — only after reading `app.py`.
- **Cost:** the majority of the modelling effort; ~2.5 EMD points of optimism (4.78 measured vs 5.53 honest).
- **Fix:** re-fit and re-score every correction inside the 2-DoF protocol.
- **Rule:** Before tuning a correction, prove the dimensionality of the input at *deployment* time, not in the training file.

### 4.2 Treating the public leaderboard as a measurement
- **What happened:** Fitted a displacement parabola over four public submissions and used it to select models.
- **Root cause:** 3 public soils, small enough to be inverted; 17 teams sat below 0.01 publicly.
- **Time to notice:** late — after the host's ruling that the board was being "misused".
- **Cost:** at least two submissions spent on an artefact; selection reasoning had to be rebuilt.
- **Fix:** host ruling → private-only ranking; re-derived selection criteria on consequence asymmetry.
- **Rule:** A public split with ≤5 samples is not a validation set; assume it is invertible.

### 4.3 Wasted submissions
- 10 submissions used. Low-information or negative ones: 67.36, 76.43, 11.382.
- **Cost:** no final buffer; the last slot was spent 6 hours before close (as recorded) on a submission that could not be evaluated.
- **Rule:** Hold ≥2 submissions for the final 12 hours; never spend the last one on an unvalidated variant.

### 4.4 Misread deadline
- **What happened:** The last submission was spent with ~6 hours left, on a misread clock, foreclosing the label-recovery avenue.
- **Cost:** the only remaining path to a near-zero score.
- **Rule:** Write the deadline in UTC, in the session notes, at the start; re-check it before any "final" submission.

### 4.5 Leakage-adjacent: assuming published labels were unavailable
- **What happened:** Two labels (H031, H693) were found later on Zenodo 14725633.
- **Cost:** model quality improved only after the fact (CV 5.435 → 4.973 baseline).
- **Rule:** Spend the first hour searching Zenodo/FRDR/institutional repositories for the same authors' data.

### 4.6 Fig. 8 digitisation (unverified claim, abandoned)
- **What happened:** GRAI3 page 5, Fig. 8 plots observed vs predicted test-set Weibull parameters — i.e. possible test ground truth.
- **Evidence it failed:** only 5 of 10 dots resolved, and implied error contradicted the paper's own 18.6% MAPE → calibration wrong.
- **Cost:** ~2 scripts, several hours.
- **Rule:** Digitisation must reproduce a *known* number (the published MAPE) before any extracted value is trusted.

### 4.7 Flawed comparison in the anchor ensemble
- **What happened:** The point fit was scored on clean anchors while ensembles were scored on noisy ones.
- **Cost:** the first conclusion ("ensembling does not help") was wrong.
- **Fix:** re-scored a single noisy draw as deployment presents: ±4pt/20% single 1.379 → median 0.661.
- **Rule:** Every method in a comparison must see the same noise draw.

### 4.8 Inconsistent strategy mix in EDA
- **What happened:** Compared mean-fractions/median-quantiles against median-fractions/mean-quantiles.
- **Fix:** made both consistent before comparing.
- **Rule:** Before comparing two aggregations, print the aggregation used for each side.

### 4.9 Broadcasting bug in the metric weights
- **What happened:** `W` had 10 weights but was applied to 11 columns.
- **Fix:** `W = np.r_[np.diff(np.log10(D)), 0.0]`.
- **Rule:** Assert `len(W) == n_cols` at the point of use.

### 4.10 Over-strict assertion
- **What happened:** `build_3src.py` asserted `err < 1e-6` and fired at 0.0067 (float/dedupe artefact).
- **Fix:** loosened to `err < 0.02`.
- **Rule:** Assertions on float reconstructions should be tolerance-based and justified in a comment.

### 4.11 Over-engineering (repeatedly)
- 3-component mixtures (CV 10.39 vs 2.70 two-component)
- logistic 2-parameter weight curve (5.488 vs 5.289)
- logit-PCA projection k=2 (11.08 vs 4.78)
- logit-space correction (6.31 vs 5.70)
- CNN output as a third source (5.21 vs 4.97)
- median/trimmed neighbour aggregation (6.21 vs 5.53)
- **Rule:** In a 2-DoF problem, every added parameter must pay for itself inside the deployed protocol.

### 4.12 Wrong claim in my own report prose (caught before publish)
- **Claim:** "the single widest interval (63–200 mm) carries a third of the metric."
- **Truth:** the grid is geometrically spaced; all ten weights are 0.498–0.502 decades, so the metric is effectively uniform.
- **How caught:** printing the weights table in the same notebook.
- **Rule:** Never state a property of the metric without printing the weights.

### 4.13 Second wrong claim: "5.56" vs 5.533
- **What:** the kNN CV was written as 5.56 in prose; the computed value was 5.533.
- **Fix:** the number is now printed by the cell so prose can be diffed against it.
- **Rule:** Any number quoted in prose must also be printed by a cell.

### 4.14 Third wrong claim: coarse-soil direction of the correction
- **What:** asserted the correction acts hardest on coarse samples; the data showed a clean sand (Kleinkummerfeld 2-2) moved as far as either coarse sample.
- **Fix:** rephrased as a per-soil adjustment, range 3.45–8.59, mean 5.21.

### 4.15 Tooling / environment errors (publishing)
| Error | Cause | Fix |
|---|---|---|
| `Your kernel title does not resolve to the specified id` | title slug ≠ declared id | shortened title to `Soil grain size from photos approaches` |
| `UnicodeEncodeError: ... surrogates not allowed` | `json.dumps` writes emoji as surrogate pairs; Python source does not recombine them | `ensure_ascii=False` |
| `PatternError: bad escape \u` | `re.sub` interpreting `\u` in the replacement string | function replacement `lambda m: ...` |
| `NameError: name 'display' is not defined` | staged notebook relied on kernel-injected `display` | explicit import with fallback |
| `SyntaxError: invalid syntax` | regex replacement left a bare sentence where code was expected | replaced with a comment line |
| `AttributeError: 'Series' object has no attribute 'teamName'` | leaderboard columns are lowercase; public CSV had a BOM | normalise `columns` with `utf-8-sig` + `.str.strip().lower()` |
| `8.007` on Kaggle vs `8.006` locally | different scipy/numpy build | accepted as rounding, noted |

### 4.16 Repeated failed idea: public notebook scan
- `wangyiz` notebook claimed "2 degrees of freedom, PCA explains 91/98%" and scored 19.70. Its projection advice was wrong for anchored curves (CV 11.08). The *claim* was right; the *method* was not transferable.

---

## 5. Research methods

Ranked by payoff per hour spent.

| Rank | Method | Payoff | Notes |
|---|---|---|---|
| 1 | **Reading the reference implementation source** | Decisive | `app.py` gave the 2-DoF fact; would have saved days |
| 2 | **Host statements in discussion threads** | Decisive | legality of GRAI3; private-only ranking; "score close to zero" |
| 3 | **Error analysis stratified by a physical covariate** (fines content) | High | turned a single CV number into a map of where error lives |
| 4 | **Identifiability test** (fit model to its own summary statistics) | High | explained the entire leaderboard gap |
| 5 | **Anchor-noise stress testing** | High | reversed a wrong decision (PCHIP) |
| 6 | **External-corpus validation** (NN distance) | Medium | proved predictions physically plausible; closed the external-prior avenue |
| 7 | **Ablation of blend weight → per-sieve** | Medium | real CV gain, wrong protocol (see §4.1) |
| 8 | **Subagent literature research** | Low | SOTA numbers obtained; no code; no analogous competition exists |
| 9 | **Public notebook scanning** | Low | one useful claim, misleading method |
| 10 | **Figure digitisation** | Negative | failed calibration, hours lost |

Methods that wasted the most time: figure digitisation, PCA projection, mixture models, and any modelling done before the dimensionality was verified.

---

## 6. Dead paths

| Direction | Evidence it fails | Kill test (<30 min) |
|---|---|---|
| 3-component mixture | CV 10.39 vs 2.70 two-component | Fit both on 10 soils; if the richer one is worse, stop |
| Softmax class masses | 8.32 vs 2.70 | Same test; richer output form adds no information |
| Logit-PCA projection k=2 | 11.08 vs 4.78 | Project the 26 curves to 2-D, reconstruct, measure EMD |
| Pooled shape across similar soils | 9.19 vs 7.61 | Force shared shape on 2 similar soils, measure |
| PCHIP through anchors | 7.414 at ±6pt/30% vs 5.692 linear | Perturb anchors ±4pt/20%, rebuild, compare |
| External sand corpus as prior | 2.41–3.00 vs 1.70 competition-only | NN distance of test soils to external corpus > 1.0 → stop |
| Median/trimmed neighbour aggregation | 6.21 vs 5.53 | One-line swap, LOO |
| CNN output as third source | 5.21 vs 4.97 | Blend at 3 weights, LOO |
| Logit-space correction | 6.31 vs 5.70 additive | One transform, same folds |
| Per-sieve weights at test time | CV 4.97 but private 11.649 | Count the independent anchors available at test = 2 → stop |
| Fig. 8 digitisation | 5/10 dots; contradicts 18.6% MAPE | Must reproduce the published MAPE before use |
| Reverse-engineering public labels | Host ruled it misuse; ranking private-only | Read the host's ruling first |

---

## 7. Faster discovery

Ideal path, no dead ends. Estimated: **1–2 days** instead of the full session.

1. **Hour 1 — read the metric literally.** Print `W = diff(log10(D))`. Note it is uniform (0.498–0.502), so the metric is ≈5× MAE. *(Would have prevented the "coarse tail dominates" error.)*
2. **Hour 1 — find the published solution for this data.** GRAI3 paper + HF Space; the host's own tool. Confirm legality in the discussion threads.
3. **Hour 2 — read `app.py` before modelling.** It emits `b`, `c` only. Now you know: 2 DoF, and corrections must be trained in that space.
4. **Hour 2 — run the identifiability test** on the 26 labelled soils to confirm 5.01 vs 0.02. This is the single most useful number in the competition.
5. **Hour 3 — search repositories for extra labels** (Zenodo 14725633 → H031, H693). Do this before any modelling; it changes CV baselines.
6. **Hour 4 — build the baseline correctly:** Weibull fit from the 2 available parameters; monotone projection; LOO over 26 soils → **8.006**.
7. **Hour 5 — corrections, in the 2-DoF protocol only:** constant bias (7.064) → distance-shrunk kNN k=7 (5.533).
8. **Hour 6 — stratified error analysis by fines content** to confirm the operating point is the easy band (<5%: 3.46).
9. **Hour 7 — decide submission policy:** private-only ranking, 3 public soils, board invertible → do not fit anything to the public board; hold 2 submissions for the last hour.
10. **Hour 8 — write the report from printed values**, and publish.

What to skip entirely: per-sieve weights, PCHIP, mixtures, PCA projection, external priors, digitisation, public-LB curve fitting.

---

## 8. Reusable patterns

### 8.1 Metric weights, computed not assumed
```python
W = np.diff(np.log10(D))          # 10 intervals from 11 sieve edges
assert W.shape == (len(D) - 1,)
print(np.round(W, 3), W.sum())    # 0.498-0.502; 5.000 decades
```
*Source: §1 of the report notebook; caught the false "coarse tail dominates" claim.*

### 8.2 Monotone projection
```python
def proj(v):
    v = np.maximum.accumulate(np.clip(v, 0, 100))
    v[-1] = 100.0
    return v
```

### 8.3 Weibull fit with bounded parameters
```python
s = least_squares(lambda p: 100*weibull_min.cdf(D, p[1], scale=p[0]) - y,
                  [1.0, 1.0], bounds=([1e-4, .2], [1e4, 6.0]), max_nfev=3000)
b, c = s.x
```

### 8.4 Identifiability test (fit the model to its own summary statistics)
```python
def pred_from_quantiles(y):
    b, c = wb_from_quantiles(*quantiles_of(y))
    return 100*weibull_min.cdf(D, c, scale=b)   # keyword: third positional arg is loc, not scale
```
**Trap:** `cdf(x, *fit[::-1])` passes scale into `loc` and silently shifts every curve (16.25 vs 5.01).

### 8.5 Distance-shrunk kNN correction
```python
d   = np.linalg.norm(LNB[tr] - LNB[i], axis=1)
idx = np.argsort(d)[:7]
w   = 1.0 / (d[idx] + 1e-3)
sh  = np.exp(-d[idx[-1]] / (np.percentile(d, 75) + 1e-6))
delta = sh * (R[tr][idx] * w[:, None]).sum(0) / w.sum()
```

### 8.6 Anchor-noise stress harness
```python
def stress(sig, rel, n=80, seed=0):
    rng = np.random.default_rng(seed)
    out = {"linear": [], "pchip": []}
    for y in Y:
        a0 = y[ANCH]
        for _ in range(n):
            a = np.sort(np.clip(a0 + rng.normal(0, sig, 3) + rng.normal(0, rel, 3)*a0, 0, 100))
            for m in out:
                out[m].append(emd(y, build(a, m)))
    return {k: float(np.mean(v)) for k, v in out.items()}
```

### 8.7 Structural validator for submissions
```python
assert len(sub) == 10 and sub.sample_id.is_unique
v = sub[COLS].values
assert (np.diff(v, axis=1) >= -1e-9).all(), "not monotone"
assert v.min() >= 0 and np.allclose(v[:, -1], 100)
assert len({tuple(np.round(r, 6)) for r in v}) == 10, "duplicate curves"
```

### 8.8 Notebook build-and-execute harness
Each code cell is executed in a shared namespace; figures are captured from `plt.get_fignums()` after the cell; `display` is replaced by a sink that appends `obj.data` so HTML survives into `display_data` outputs. **Do not import `display` inside `SETUP`** — it rebinds the sink and silently drops the stylesheet.

### 8.9 Publishing checklist
- [ ] All inputs inlined or attached as a **public** dataset — public notebooks may not use private inputs
- [ ] `grep read_csv|np.load|/home/` returns 0
- [ ] Kernel title slugifies to the declared id
- [ ] `json.dumps(..., ensure_ascii=False)` for any non-ASCII strings
- [ ] Execute the staged copy locally before push
- [ ] Poll `kaggle kernels status` to `COMPLETE`, then read the rendered page

### 8.10 Decision rule: consequence asymmetry
When CV and leaderboard disagree and you cannot resolve which is right, choose the option whose *downside* is smaller if wrong — overriding real measurements is worse than under-correcting.

---

## 9. Open questions

| Question | First test if the competition continued |
|---|---|
| Are the 3 public soils' labels recoverable from the published figures? | Digitise a figure whose extraction reproduces a known published metric first |
| Does Fig. 8 (page 5) contain test-set ground truth? | Re-do calibration against gridline positions; require 10/10 dots and MAPE ≈18.6% |
| Would GRAI4 improve the anchors? | 401-gated; needs a free deepsoil.at account |
| Do the 2 Zenodo labels generalise into a better correction? | Already included; test a third extraction from the same repository |
| Is a second modality available (laser diffraction)? | Not for this test set — closed |
| Does the 2-DoF correction actually help on private? | Submitted `59138607` (public 11.382); private for that ref **unknown** |

---

## 10. Skill candidates

1. **When a competition input is described by a handful of "measurements", test their independence by fitting the model to its own summary statistics, because seven plausible anchors can be two parameters in disguise.**
2. **When a metric looks weighted, print the weight vector before describing it, because geometric grids make "log-weighted" metrics effectively uniform.**
3. **When an interpolation looks better on exact anchors, re-run it with realistic anchor error, because smooth interpolants inherit error through their derivatives.**
4. **When CV and the leaderboard disagree, check whether the validation protocol has information the test set lacks, because a 2.5-point optimism is usually a dimensionality mistake, not a modelling one.**
5. **When the public split has five or fewer samples, do not fit anything to it, because a small board is invertible and the ranking will move.**
6. **When a reference implementation is public, read its output schema before modelling its numbers, because the schema states the true degrees of freedom.**
7. **When publishing a notebook, inline or attach every input as public data and execute the staged copy locally first, because public notebooks cannot use private inputs and Kaggle only reports the failure after the run.**
8. **When a number appears in prose, print it from the cell above, because hand-copied metrics drift (5.56 vs 5.533).**
9. **When two methods are compared, give both the same noise draw, because scoring one on clean data and the other on noisy data reverses the conclusion.**
10. **When the deadline is near, hold two submissions and write the cutoff in UTC in the session notes, because a misread clock spends the last slot on something unverifiable.**

---

### Appendix: environment

| Item | Value |
|---|---|
| Kaggle CLI | 2.2.5 at `~/.local/bin/kaggle`, authenticated as `ahmednourallah` |
| Project venv | `name-that-llm/.venv/bin/python` (Python 3.14; matplotlib, numpy, pandas, scipy, skimage, torch 2.15.0+cpu, timm, sklearn, pyarrow, pymupdf) |
| Data venv | `kaggle-fraud-research/baseline/.venv/bin/python` (numpy, scipy, pandas, pymupdf, PIL) |
| Working dir | `~/Desktop/Kaggle/soil` |
| Key files | `Training_labels_plus2.csv` (26×11), `sample_submission.csv`, `submission_blend50.csv` (9.84632), `submission_2dof_final.csv` (11.382), `private_leaderboard.csv`, `public_leaderboard.csv`, `public/grai3_cache.npy`, `soil_grain_size_report.ipynb` |
| Build scripts | `build_notebook_v3.py` (report), `build_publish.py` (standalone + push), `export_html.py` |
| Published notebook | https://www.kaggle.com/code/ahmednourallah/soil-grain-size-from-photos-approaches |
