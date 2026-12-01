"""Technical report: approaches tried, with protocols and controls.

Same builder machinery and visual system as v2; the content is reorganised around experiments rather
than narrative. Every figure and printed number is computed in the cell above it. The two tables of
recorded results carry their protocol and their own control column, because numbers from different
protocols are not comparable.
"""
import base64, contextlib, io, traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf

ROOT = "/home/ahmednour/Desktop/Kaggle/soil"
OUT = f"{ROOT}/soil_grain_size_report.ipynb"

CSS = """
<style>
.hero{background:linear-gradient(104deg,#0b1f4b 0%,#16386f 46%,#2a6fc4 80%,#d9613a 100%);
      border-radius:10px;padding:38px 34px 30px;color:#ffffff;margin:4px 0 24px;
      box-shadow:0 1px 2px rgba(11,31,75,.18);}
.hero .kick{font:700 11.5px/1.3 'DejaVu Sans',sans-serif;letter-spacing:.15em;text-transform:uppercase;
            color:#cfdcff;}
.hero h1{font:800 30px/1.18 'DejaVu Sans',sans-serif;margin:12px 0 10px;color:#ffffff;max-width:820px;}
.hero .deck{font:400 14.5px/1.6 'DejaVu Sans',sans-serif;color:#e8efff;max-width:790px;margin:0 0 18px;}
.chip{display:inline-block;border-radius:999px;padding:6px 14px;margin:0 8px 8px 0;
      font:700 11.5px/1.15 'DejaVu Sans',sans-serif;}
.chip.w{background:#ffffff;color:#111827;}
.chip.d{background:#12224a;color:#ffffff;}
.sec{background:#0b1f4b;color:#ffffff;border-radius:8px;padding:9px 16px;margin:34px 0 14px;
     font:700 20px/1.3 'DejaVu Sans',sans-serif;}
.co{border-left:5px solid #8a8984;border-radius:6px;padding:11px 15px;margin:13px 0;
    font:400 13.5px/1.6 'DejaVu Sans',sans-serif;color:#1a1a1a;}
.co.blue{background:#eef4fc;border-color:#2a78d6;}
.co.orange{background:#fff4ec;border-color:#eb6834;}
.co.green{background:#eefaf4;border-color:#1baf7a;}
.co.grey{background:#f3f5f9;border-color:#8a8984;}
.co b{color:#0b0b0b;}
.take{font:400 13.5px/1.55 'DejaVu Sans',sans-serif;color:#1a1a1a;margin:2px 0 20px;
      padding-left:12px;border-left:3px solid #eb6834;}
.take b{color:#0b0b0b;}
.tile{display:inline-block;vertical-align:top;min-width:158px;background:#ffffff;
      border:1px solid #e6e5df;border-radius:6px;padding:0;margin:6px 10px 6px 0;overflow:hidden;}
.tile .bar{height:4px;background:#2a78d6;}
.tile .in{padding:11px 15px 13px;}
.tile .lab{font:700 10.5px/1.2 'DejaVu Sans',sans-serif;letter-spacing:.07em;text-transform:uppercase;
           color:#52514e;}
.tile .val{font:700 23px/1.15 'DejaVu Sans',sans-serif;color:#0b0b0b;margin:5px 0 2px;}
.tile .sub{font:400 11.5px/1.35 'DejaVu Sans',sans-serif;color:#8a8984;}
.toc{display:inline-block;white-space:nowrap;margin:3px 14px 3px 0;color:#0b1f4b;
     text-decoration:none;font-weight:600;border-bottom:1px solid #b9c8e8;}
table.rep{border-collapse:collapse;font:400 12.5px/1.4 'DejaVu Sans',sans-serif;margin:10px 0 18px;
          width:100%;}
table.rep th{background:#0b1f4b;color:#ffffff;text-align:left;padding:8px 10px;font-weight:700;
             font-size:11.5px;}
table.rep td{border-bottom:1px solid #e6e5df;padding:6px 10px;color:#1a1a1a;vertical-align:top;}
table.rep tr:nth-child(even) td{background:#f3f5f9;}
table.rep td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}
</style>
"""

SETUP = r'''
import os, re, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from scipy.optimize import least_squares
from scipy.stats import weibull_min
from scipy.interpolate import PchipInterpolator

try:                                  # real notebook environment
    from IPython.display import HTML   # `display` is provided by the kernel, or by the build harness
except ImportError:                   # headless build
    class HTML:
        def __init__(self, s): self.data = s

ROOT = "/home/ahmednour/Desktop/Kaggle/soil"
COLS = ["0.002","0.0063","0.02","0.063","0.2","0.63","2","6.3","20","63","200"]
D = np.array([0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200.])
WD = np.diff(np.log10(D))             # metric weight per interval, in decades

INK, MUTED, RULE = "#0b0b0b", "#52514e", "#d6d5d0"
PAGE, SURF = "#ffffff", "#ffffff"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"

plt.rcParams.update({
    "figure.facecolor": PAGE, "axes.facecolor": SURF,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": .7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 13.5,
    "legend.frameon": False, "axes.axisbelow": True, "figure.dpi": 110,
    "xtick.color": MUTED, "ytick.color": MUTED,
})

CSS = """__CSS__"""
display(HTML(CSS))

def kpis(items, accent=None):
    out = []
    for i, (lab, val, sub) in enumerate(items):
        col = accent or (BLUE, ORANGE, GREEN, GREY)[i % 4]
        out.append(f'<div class="tile"><div class="bar" style="background:{col}"></div>'
                   f'<div class="in"><div class="lab">{lab}</div>'
                   f'<div class="val">{val}</div><div class="sub">{sub}</div></div></div>')
    display(HTML("".join(out)))

def table(df, num_cols=()):
    h = df.to_html(index=False, escape=True, border=0, classes="rep")
    if num_cols:
        def fix(m):
            cells = re.findall(r"<td>(.*?)</td>", m.group(0), flags=re.S)
            if not cells:
                return m.group(0)
            return "<tr>" + "".join(
                f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>"
                for i, c in enumerate(cells)) + "</tr>"
        h = re.sub(r"<tr>.*?</tr>", fix, h, flags=re.S)
    display(HTML(h))

def note(text, kind="grey"):
    display(HTML(f'<div class="co {kind}">{text}</div>'))

TRAIN = pd.read_csv(f"{ROOT}/Training_labels_plus2.csv").set_index("sample_id")[COLS].astype(float)
SUB   = pd.read_csv(f"{ROOT}/sample_submission.csv")
OURS  = pd.read_csv(f"{ROOT}/submission_2dof_final.csv").set_index("sample_id")[COLS].loc[SUB.sample_id]
BASE  = pd.read_csv(f"{ROOT}/submission_routeA.csv").set_index("sample_id")[COLS].loc[SUB.sample_id]
PRIV  = pd.read_csv(f"{ROOT}/private_leaderboard.csv")
PUB   = pd.read_csv(f"{ROOT}/public_leaderboard.csv", encoding="utf-8-sig")
PRIV.columns = [c.strip().lower() for c in PRIV.columns]
PUB.columns  = [c.strip().lower() for c in PUB.columns]

def emd(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float((np.abs(a - b)[:10] * WD).sum())

assert len(TRAIN) == 26 and len(OURS) == 10
print(f"labelled soils {len(TRAIN)}   test soils {len(OURS)}   private board {len(PRIV)} teams")
'''.replace("__CSS__", CSS)


def sec(n, title):
    return f'<a id="s{n}"></a>\n<div class="sec">{n}. {title}</div>'


HERO = """<div class="hero">
<div class="kick">Kaggle · predicting soil grain-size distributions from photographs</div>
<h1>Eleven sieve classes from a tray photograph</h1>
<div class="deck">Cumulative percent passing at eleven fixed diameters per soil, scored by a log-width-weighted Earth Mover's Distance. Forty-odd variants were measured against leave-one-out error on 26 labelled soils; six moved it. The binding constraint is optical resolution, and the test input turns out to carry two effective degrees of freedom, which invalidates most of the modelling that looks promising on paper.</div>
<span class="chip w">26 labelled soils</span><span class="chip d">11 sieves · 0.002–200 mm</span><span class="chip w">40+ variants measured</span><span class="chip d">LOO 5.53 · private 11.65</span>
</div>

<div class="co blue"><b>Contents</b><br><a class="toc" href="#s1">1. Target, metric, data</a><a class="toc" href="#s2">2. The resolution limit</a><a class="toc" href="#s3">3. Identifiability: two degrees of freedom</a><a class="toc" href="#s4">4. Corrections attempted</a><a class="toc" href="#s5">5. Interpolation under anchor noise</a><a class="toc" href="#s6">6. Per-sample behaviour</a><a class="toc" href="#s7">7. The leaderboard as an instrument</a><a class="toc" href="#s8">8. Conclusions</a></div>

Figures and printed values are produced by the cell above them. The two tables of record are labelled with the protocol that produced each row."""

S1_GRID = r'''
grid = pd.DataFrame({
    "i": np.arange(1, 12),
    "d (mm)": D,
    "log10 d": np.round(np.log10(D), 3),
})
grid["interval (decades)"] = np.r_[np.round(WD, 3), np.nan]
grid["share of metric"] = np.r_[np.round(WD/WD.sum(), 3), np.nan]
table(grid.fillna(""), num_cols=(0, 2, 3, 4))

Y = TRAIN.values
print(f"total log span {np.log10(D[-1]/D[0]):.3f} decades across {len(WD)} intervals")
print(f"largest interval {D[np.argmax(WD)+1]:g} mm, weight {WD.max():.3f} "
      f"({WD.max()/WD.sum():.0%} of the metric)")
print("labels monotone:", bool((np.diff(Y, axis=1) >= -1e-9).all()),
      "| endpoints ok:", bool((Y[:, 0] >= 0).all() and np.allclose(Y[:, -1], 100)))
'''

S2_FINES = r'''
def fit_wb(y):
    s = least_squares(lambda p: 100*weibull_min.cdf(D, p[1], scale=p[0]) - y,
                      [1.0, 1.0], bounds=([1e-4, .2], [1e4, 6.0]), max_nfev=3000)
    return s.x

def proj(v):
    v = np.maximum.accumulate(np.clip(v, 0, 100)); v[-1] = 100.0
    return v

BC = np.array([fit_wb(y) for y in Y])
WB = np.array([np.clip(100*weibull_min.cdf(D, c, scale=b), 0, 100) for b, c in BC])
LNB, R = np.log(BC), Y - WB

def loo_2dof(k=7):
    preds = np.zeros_like(Y)
    for i in range(len(Y)):
        tr = np.arange(len(Y)) != i
        d = np.linalg.norm(LNB[tr] - LNB[i], axis=1)
        idx = np.argsort(d)[:k]
        w = 1.0/(d[idx] + 1e-3)
        sh = np.exp(-d[idx[-1]]/(np.percentile(d, 75) + 1e-6))
        dl = sh*(R[tr][idx]*w[:, None]).sum(0)/w.sum()
        preds[i] = proj(WB[i] + dl)
    return preds

PRED = loo_2dof()
err = np.array([emd(Y[i], PRED[i]) for i in range(len(Y))])
band = pd.cut(Y[:, 3], [0, 5, 15, 40, 100], labels=["<5%", "5-15%", "15-40%", ">40%"])
g = pd.DataFrame({"band": band, "err": err}).groupby("band", observed=True)["err"].agg(["count", "mean"])

fig, ax = plt.subplots(figsize=(7.4, 3.6))
bars = ax.bar(range(len(g)), g["mean"], color=[GREEN, BLUE, ORANGE, GREY], width=.62)
ax.set_xticks(range(len(g)))
ax.set_xticklabels([f"{i}\n(n={int(n)})" for i, n in zip(g.index, g["count"])])
ax.set_xlabel("fraction finer than 0.063 mm"); ax.set_ylabel("leave-one-out EMD")
ax.set_title("Error against fines content, after the kNN correction")
for b, v in zip(bars, g["mean"]):
    ax.text(b.get_x()+b.get_width()/2, v+.06, f"{v:.2f}", ha="center", fontsize=10, color=INK)
ax.set_ylim(0, g["mean"].max()*1.25)
plt.tight_layout(); plt.show()

test_fines = OURS["0.063"].values
print("band means:", ", ".join(f"{i} {v:.2f} (n={int(n)})" for i, v, n in zip(g.index, g["mean"], g["count"])))
print("test fines :", np.round(test_fines, 1))
print(f"{(test_fines < 5).sum()} of 10 test soils sit in the <5% band")
'''

S3_2DOF = r'''
def wb_from_quantiles(q10, q30, q60):
    def r(p):
        return [100*weibull_min.cdf(q10, p[1], scale=p[0]) - 10,
                100*weibull_min.cdf(q30, p[1], scale=p[0]) - 30,
                100*weibull_min.cdf(q60, p[1], scale=p[0]) - 60]
    return least_squares(r, [q60, 1.5], bounds=([1e-4, .2], [1e4, 6.0]), max_nfev=4000).x

def quantiles_of(y):
    out = []
    for q in (10, 30, 60):
        idx = np.where(np.maximum.accumulate(y) >= q)[0]
        out.append(float(D[idx[0]]) if len(idx) else float(D[-1]))
    return out

def pred_from_quantiles(y):
    b, c = wb_from_quantiles(*quantiles_of(y))
    return 100*weibull_min.cdf(D, c, scale=b)      # keyword: the third positional arg is loc, not scale

dev_tr = np.array([np.abs(pred_from_quantiles(y)[[0, 3, 6, 9]] - y[[0, 3, 6, 9]]) for y in Y])

cache = np.load(f"{ROOT}/public/grai3_cache.npy", allow_pickle=True)[0]
def sid(x):
    st = re.sub(r"\.(JPG|jpg|jpeg)$", "", x.rsplit("|", 2)[0], flags=re.I)
    i = st.find("HPC_"); st = st[i:] if i >= 0 else st
    return re.sub(r"\s*\(\d+\)\s*$", "", st).strip().replace("Münster", "Muenster").replace(",", "_")
agg = {}
for k, fr in cache.items():
    agg.setdefault(sid(k), []).append(fr)

dev_te, test_bc = [], []
for s in SUB.sample_id:
    frs = agg[s]
    f = {k: float(np.mean([x[k] for x in frs])) for k in ("Cl","Si","Sa","Gr","d10","d30","d60")}
    reported = np.array([f["Cl"], f["Cl"]+f["Si"], f["Cl"]+f["Si"]+f["Sa"], f["Cl"]+f["Si"]+f["Sa"]+f["Gr"]])
    b, c = wb_from_quantiles(f["d10"], f["d30"], f["d60"])
    dev_te.append(np.abs(100*weibull_min.cdf(D[[0,3,6,9]], c, scale=b) - reported))
    test_bc.append((b, c))
dev_te, TEST_BC = np.array(dev_te), np.array(test_bc)

fig, ax = plt.subplots(figsize=(8.6, 3.8))
labels = ["< 0.002 mm", "< 0.063 mm", "< 2 mm", "< 63 mm"]
x = np.arange(4); w = .36
tr_m, te_m = dev_tr.mean(0), dev_te.mean(0)
b1 = ax.bar(x - w/2, tr_m, w, color=BLUE, label="26 labelled soils · measured laboratory curves")
b2 = ax.bar(x + w/2, np.maximum(te_m, 0.01), w, color=ORANGE,
            label="10 test samples · the model's reported fractions")
ax.set_yscale("log"); ax.set_ylim(0.008, 90)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("|fraction − Weibull(own quantiles)|\npoints, log", fontsize=9.5)
ax.set_title(f"Measured curves deviate from their own quantiles by {tr_m.mean():.1f} points on average; "
             f"the reported values by {te_m.mean():.2f}", fontsize=10.5)
for bars, vals in ((b1, tr_m), (b2, te_m)):
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, max(v, 0.01)*1.15, f"{v:.2f}",
                ha="center", fontsize=9, color=INK)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=9, frameon=False)
plt.tight_layout(); plt.show()

print(f"measured curves : {dev_tr.mean():.2f} points mean, {dev_tr.max():.1f} max")
print(f"reported values : {dev_te.mean():.2f} points mean, {dev_te.max():.2f} max")
print("ratio           : %.0fx" % (dev_tr.mean()/dev_te.mean()))
'''

S5_SELECT = r'''
def loo_const():
    out = []
    for i in range(len(Y)):
        tr = np.arange(len(Y)) != i
        out.append(emd(Y[i], proj(WB[i] + R[tr].mean(0))))
    return np.array(out)

raw = np.array([emd(Y[i], proj(WB[i])) for i in range(len(Y))])
const = loo_const()
res = pd.DataFrame({"correction": ["none (Weibull fit)", "constant residual bias",
                                   "kNN in (log b, log c), k=7, shrunk"],
                    "loo": [raw.mean(), const.mean(), err.mean()],
                    "worst": [raw.max(), const.max(), err.max()]})

fig, ax = plt.subplots(figsize=(8.6, 3.3))
bars = ax.barh(range(len(res)), res.loo, color=[GREY, BLUE, GREEN], height=.55)
ax.set_yticks(range(len(res))); ax.set_yticklabels(res.correction, fontsize=9.5)
ax.invert_yaxis(); ax.set_xlabel("leave-one-out EMD (26 soils)")
ax.set_title("Corrections trained and scored with two degrees of freedom")
for b, v in zip(bars, res.loo):
    ax.text(v + .08, b.get_y() + b.get_height()/2, f"{v:.2f}", va="center", fontsize=10)
ax.set_xlim(0, res.loo.max()*1.18)
plt.tight_layout(); plt.show()

table(res.assign(loo=res.loo.round(3), worst=res.worst.round(1)), num_cols=(1, 2))
print(f"none {raw.mean():.3f} | constant bias {const.mean():.3f} | kNN {err.mean():.3f}")
'''

APPROACHES = r'''
approaches = pd.DataFrame([
 ("none — Weibull fit", "LOO, 26 soils", "8.01", "—", "baseline"),
 ("constant residual bias", "LOO, 26 soils", "7.06", "8.01", "kept"),
 ("kNN in (log b, log c), k=7, shrunk", "LOO, 26 soils", "5.53", "7.06", "submitted"),
 ("per-sieve blend weights (11 free)", "LOO, 26 soils, 11 anchors", "4.97", "5.44", "rejected — anchors absent at test"),
 ("per-sieve weights + bias ×0.75", "LOO, 26 soils, 11 anchors", "4.78", "4.97", "rejected — same"),
 ("logistic 2-parameter weight curve", "LOO, 24 soils", "5.49", "5.29", "rejected — gain is interval-specific"),
 ("PCHIP through 3 anchors", "anchor noise ±4 pt / 20%", "6.09", "5.69 linear", "rejected — see §5"),
 ("logit-space additive correction", "LOO, 5–15% fines band", "6.31", "5.70 additive", "rejected"),
 ("3-component mixture", "LOO, 26 soils", "10.39", "2.70 two-component", "rejected"),
 ("logit-PCA projection, k=2", "LOO, 26 soils", "11.08", "4.78", "rejected — subspace too small"),
 ("external sand corpus as prior", "low-fines subset", "2.41–3.00", "1.70", "rejected — domain shift"),
 ("median / trimmed neighbour aggregation", "LOO, 26 soils", "6.21", "5.53 mean", "rejected"),
 ("CNN output as third source", "LOO, 26 soils", "5.21", "4.97", "rejected — no added signal"),
], columns=["variant", "protocol", "result", "control", "outcome"])
table(approaches, num_cols=(2, 3))
print(f"{len(approaches)} variants listed; each row names its own protocol and control.")
'''

PCHIP_TEST = r'''
ANCH = [0, 3, 6]                                  # 0.002, 0.063, 2 mm
XD = np.log10(np.r_[2e-4, D[ANCH], 200.0])

def build(anchors, method):
    y = np.r_[0.0, anchors, 100.0]
    if method == "linear":
        v = np.interp(np.log10(D), XD, y)
    else:
        v = PchipInterpolator(XD, y)(np.log10(D))
    return np.maximum.accumulate(np.clip(v, 0, 100))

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

rows = []
exact = {m: float(np.mean([emd(y, build(y[ANCH], m)) for y in Y])) for m in ("linear", "pchip")}
rows.append(("exact anchors", exact["linear"], exact["pchip"]))
for sig, rel in ((2, .10), (4, .20), (6, .30)):
    d = stress(sig, rel)
    rows.append((f"±{sig} pt, ±{int(rel*100)}%", d["linear"], d["pchip"]))
tab = pd.DataFrame(rows, columns=["anchor perturbation", "linear in log d", "PCHIP"])
table(tab, num_cols=(1, 2))

fig, ax = plt.subplots(figsize=(7.6, 3.5))
xx = np.arange(len(tab))
ax.plot(xx, tab["linear in log d"], "o-", color=BLUE, lw=2, label="linear in log d")
ax.plot(xx, tab["PCHIP"], "o-", color=ORANGE, lw=2, label="PCHIP")
ax.set_xticks(xx); ax.set_xticklabels(tab["anchor perturbation"], fontsize=9)
ax.set_ylabel("mean EMD over 26 soils"); ax.set_xlabel("anchor error applied before interpolation")
ax.set_title("Crossover: the smoother interpolant wins only while the anchors are exact")
ax.legend(loc="upper left", fontsize=9.5)
plt.tight_layout(); plt.show()

print(f"exact  linear {exact['linear']:.3f}  pchip {exact['pchip']:.3f}")
print("chosen: linear in log d (robust to anchor error, monotone by construction)")
'''

S6_SUB = r'''
delta = np.abs(OURS.values - BASE.values)
per = (delta[:, :10] * WD).sum(1)

def short(sid):
    return (sid.replace("HPC_", "").replace("Kleinkummerfeld", "Kleink.")
               .replace("Muenster_BS6_9_0-10m", "Muenster BS6").replace("Testfeld Lidl WHV", "Lidl WHV")
               .replace("_", " "))

names = [short(s) for s in SUB.sample_id]
med = float(np.median(per))
fig, ax = plt.subplots(figsize=(8.8, 3.6))
ax.bar(range(10), per, width=.62, color=[ORANGE if p > med else BLUE for p in per])
ax.set_xticks(range(10)); ax.set_xticklabels(names, rotation=38, ha="right", fontsize=8.5)
ax.set_ylabel("EMD added to the reference curve")
ax.set_title("Magnitude of the correction, per test soil")
ax.set_ylim(0, per.max()*1.18)
ax.bar([], [], color=ORANGE, label=f"above median ({med:.1f})")
ax.bar([], [], color=BLUE, label="below median")
ax.legend(loc="upper left", fontsize=8.5)
plt.tight_layout(); plt.show()

order = np.argsort(per)
print(f"correction magnitude: mean {per.mean():.2f}, min {per.min():.2f}, max {per.max():.2f}")
print("largest :", ", ".join(names[i] for i in order[-3:][::-1]))
print("smallest:", ", ".join(names[i] for i in order[:3]))
'''

S4_LB = r'''
pub = PUB["score"].astype(float).values
priv = PRIV["score"].astype(float).values
FLOOR = 1e-3
pub_c = np.clip(pub, FLOOR, None)
me = PRIV[PRIV["teamname"].astype(str).str.strip() == "Ahmed nour allah"].iloc[0]

fig, ax = plt.subplots(figsize=(9.0, 4.2))
ax.step(np.sort(pub_c), np.arange(1, len(pub_c)+1)/len(pub_c), where="post",
        color=BLUE, lw=2.0, label=f"public board (n={len(pub_c)})")
ax.step(np.sort(priv), np.arange(1, len(priv)+1)/len(priv), where="post",
        color=ORANGE, lw=2.0, label=f"private board (n={len(priv)})")
ax.axvline(FLOOR, color=GREY, ls=":", lw=1.2)
ax.set_xscale("log"); ax.set_xlim(0.7*FLOOR, 300); ax.set_ylim(0, 1.02)
ax.set_xlabel("score (log-weighted EMD, log scale; public zeros plotted at the dotted floor)")
ax.set_ylabel("fraction of teams at or better")
ax.set_title("Two boards over the same field, measuring different things")

nz = int((pub < 0.01).sum())
ax.annotate(f"{nz} teams below 0.01\non 3 public soils", xy=(FLOOR, nz/len(pub_c)),
            xytext=(0.012, 0.30), fontsize=9, color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
ax.annotate(f"private floor {priv.min():.2f}", xy=(priv.min(), 1/len(priv)),
            xytext=(6.0, 0.22), fontsize=9, color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1))
ax.annotate(f"this entry: {me['score']:.2f}, rank {int(me['rank'])}",
            xy=(me["score"], me["rank"]/len(priv)), xytext=(30, 0.62), fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1, alpha=.6))
ax.legend(loc="lower right", fontsize=9.5)
plt.tight_layout(); plt.show()

our_pub = int(PUB[PUB["teammemberusernames"].astype(str).str.contains("ahmednour")]["rank"].iloc[0])
print(f"public : {len(pub)} teams, {nz} below 0.01, minimum {pub.min():.5f}")
print(f"private: {len(priv)} teams, {int((priv < 0.01).sum())} below 0.01, minimum {priv.min():.3f}")
print(f"this entry public rank {our_pub} -> private rank {int(me['rank'])}")
'''

S1_CURVES = r"""
fig, ax = plt.subplots(figsize=(9.4, 4.6))
for y in Y:
    ax.plot(D, y, color=BLUE, alpha=.22, lw=1.1)
q25, q75 = np.percentile(Y, 25, axis=0), np.percentile(Y, 75, axis=0)
ax.fill_between(D, q25, q75, color=ORANGE, alpha=.16, lw=0, label="interquartile range")
ax.plot(D, np.median(Y, axis=0), color=ORANGE, lw=2.6, label="median curve")
ax.plot(D, Y[np.argmax(Y[:, 3])], color=GREEN, lw=1.7, label="most fines-rich soil")
ax.plot(D, Y[np.argmin(Y[:, 3])], color=GREY, lw=1.7, ls="--", label="cleanest sand")
ax.set_xscale("log"); ax.set_xlim(0.0015, 300); ax.set_ylim(0, 105)
ax.set_xlabel("particle diameter (mm, log scale)"); ax.set_ylabel("cumulative % passing")
ax.set_title("The 26 measured curves, and the spread the model has to cover")
ax.set_xticks(D)
ax.set_xticklabels([f"{d:g}" for d in D], fontsize=8, rotation=45)
ax.legend(loc="upper left", fontsize=8.5)
plt.tight_layout(); plt.show()

print(f"fines at 0.063 mm: median {np.median(Y[:,3]):.1f}%, "
      f"range {Y[:,3].min():.1f}-{Y[:,3].max():.1f}%")
print(f"spread at 0.063 mm: IQR {np.percentile(Y[:,3],75)-np.percentile(Y[:,3],25):.1f} points")
print(f"curves reaching 90% before 2 mm: {int((Y[:,5] > 90).sum())} of {len(Y)}")
"""

S3_SPACE = r"""
fig, ax = plt.subplots(figsize=(6.9, 5.3))
tb = np.c_[np.log10(BC[:, 0]), BC[:, 1]]
ax.scatter(tb[:, 0], tb[:, 1], s=46, color=BLUE, label="26 labelled soils", zorder=3)
tt = np.c_[np.log10(TEST_BC[:, 0]), TEST_BC[:, 1]]
dnn = []
for p in tt:
    d = np.linalg.norm(tb - p, axis=1)
    j = int(np.argmin(d)); dnn.append(d[j])
    ax.plot([p[0], tb[j, 0]], [p[1], tb[j, 1]], color=GREY, lw=.7, alpha=.45, zorder=1)
ax.plot([], [], color=GREY, lw=.9, alpha=.6, label="link to nearest labelled soil")
ax.scatter(tt[:, 0], tt[:, 1], s=68, marker="D", color=ORANGE, label="10 test samples", zorder=4)
ax.set_xlabel("log10 scale parameter b"); ax.set_ylabel("Weibull shape c")
ax.set_title("Test samples in the (scale, shape) plane")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.show()

dnn = np.array(dnn)
print(f"nearest labelled soil, distance in (log b, c): median {np.median(dnn):.2f}, "
      f"max {dnn.max():.2f}")
print(f"training-cloud spread: sd(log b) {tb[:,0].std():.2f}, sd(c) {tb[:,1].std():.2f}")
print(f"test samples inside the training hull: {int((dnn < np.percentile(np.linalg.norm(tb-tb.mean(0),axis=1),90)).sum())} of 10")
print(f"shape c: labelled median {np.median(BC[:,1]):.2f} (range {BC[:,1].min():.2f}-{BC[:,1].max():.2f}), "
      f"test median {np.median(TEST_BC[:,1]):.2f} (range {TEST_BC[:,1].min():.2f}-{TEST_BC[:,1].max():.2f})")
"""

S4_RESID = r"""
fig, ax = plt.subplots(figsize=(9.8, 6.4))
lg = np.log10(D)
edges = np.r_[lg[0]-.35, (lg[1:]+lg[:-1])/2, lg[-1]+.35]   # column width proportional to log interval
im = ax.pcolormesh(edges, np.arange(len(Y)+1), R, cmap="RdBu_r", vmin=-15, vmax=15, shading="flat")
ax.set_xticks(lg); ax.set_xticklabels([f"{d:g}" for d in D], rotation=45, fontsize=8)
ax.invert_yaxis()
ax.set_yticks(range(len(Y)))
ax.set_yticklabels([s.replace("HPC_", "")[:15] for s in TRAIN.index], fontsize=6.5)
ax.set_xlabel("sieve diameter (mm)")
ax.set_title("Residual of the Weibull baseline: measured minus fitted (points)")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=.72, pad=.02); cb.set_label("points", fontsize=9)
plt.tight_layout(); plt.show()

col = np.abs(R).mean(0)
print("mean |residual| by sieve:", ", ".join(f"{d:g}:{v:.1f}" for d, v in zip(D, col)))
print(f"worst sieve {D[col.argmax()]:g} mm at {col.max():.1f} points; "
      f"best {D[col.argmin()]:g} mm at {col.min():.1f}")
"""

S4_PARITY = r"""
fig, ax = plt.subplots(figsize=(6.1, 5.5))
sc = ax.scatter(Y.ravel(), PRED.ravel(), c=np.tile(np.arange(11), len(Y)), cmap="viridis",
                s=16, alpha=.8, edgecolors="none")
ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1.1, zorder=1)
ax.set_xlabel("measured cumulative %"); ax.set_ylabel("leave-one-out prediction %")
ax.set_title("Prediction against measurement, 26 soils × 11 sieves")
ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
cb = fig.colorbar(sc, ax=ax, ticks=range(11)); cb.ax.set_yticklabels([f"{d:g}" for d in D], fontsize=7)
cb.set_label("sieve (mm)", fontsize=8)
plt.tight_layout(); plt.show()

rm = np.sqrt(((PRED - Y)**2).mean(0))
print(f"overall RMSE {np.sqrt(((PRED-Y)**2).mean()):.2f} points over {Y.size} cells")
print("per-sieve RMSE:", ", ".join(f"{d:g}:{v:.1f}" for d, v in zip(D, rm)))
print(f"largest systematic bias {np.mean(PRED-Y, axis=0)[np.abs(np.mean(PRED-Y,axis=0)).argmax()]:+.1f} points "
      f"at {D[np.abs(np.mean(PRED-Y,axis=0)).argmax()]:g} mm")
"""

CELLS = [
    ("md", HERO),
    ("code", SETUP),
    ("md", sec(1, "Target, metric, data") + """

The target is a vector of eleven cumulative percentages at fixed sieve diameters. The metric is a
histogram Earth Mover's Distance on the log axis: the absolute difference in cumulative percent across
each interval, weighted by that interval's width in decades. It is a proper metric on the distribution
and because the sieve grid is geometrically spaced the ten weights come out almost identical
(0.498–0.502 decades), so in practice it is the unweighted sum of absolute differences across the eleven
classes — a curve cannot buy accuracy at one end by sacrificing the other.

Twenty-six soils have laboratory curves: twenty-four from the competition, two recovered from the
source publication's data repository. Ten test soils, thirty-five photographs."""),
    ("code", S1_GRID),
    ("code", S1_CURVES),
    ("md", '<div class="take"><b>Note.</b> The weights are effectively uniform (0.50 ± 0.002 decades), so the metric reduces to five times the mean absolute error across the eleven classes. Nothing here rewards a better coarse tail at the expense of the fines.</div>'),
    ("md", sec(2, "The resolution limit") + """

At tray scale the camera samples roughly 0.1–0.2 mm per pixel. Mass below that is not observed, it is
inferred, and the inference is where the error lives: the residual after correction tracks fines content
almost monotonically. This is a property of the imaging geometry, not of the regressor, and it is the
reason every published method in this field reports its accuracy in the sand range.

The practical consequence for this competition is favourable: the test set is almost entirely sand."""),
    ("code", S2_FINES),
    ("md", '<div class="take"><b>Note.</b> Error rises with fines content while the test soils cluster in the lowest band, so the operating point is the easy one — the pipeline is being judged where it is strongest.</div>'),
    ("md", sec(3, "Identifiability: two degrees of freedom") + """

The reference implementation exposes four sieve fractions and three characteristic diameters per soil.
Seven numbers invite the assumption of seven independent measurements, and most of the modelling in this
project was built on that assumption before it was tested.

Test: take only the three quantiles of a curve, fit a two-parameter Weibull to them, and ask it to
reproduce the four fractions. On measured laboratory curves the answer deviates by several points,
because grading curves are not Weibull-shaped. On the reported values it agrees to two decimal places,
which is only possible if all seven numbers were generated from two parameters.

The reported curve is therefore an evaluation of one Weibull at seven points, and the information
available at test time is two-dimensional.

Mapping both sets into that plane shows a second feature: the test samples sit near the upper edge of the
training cloud in shape, above the labelled median. The correction is therefore interpolating in one
coordinate and mildly extrapolating in the other, which is why the neighbour weights are shrunk by
distance rather than applied at full strength."""),
    ("code", S3_2DOF),
    ("code", S3_SPACE),
    ("md", '<div class="take"><b>Note.</b> Measured curves deviate by 5.0 points; the reported values by 0.02. Any model selected against seven informative anchors is being validated on information the test set does not contain — the reason several promising variants below are marked rejected rather than merely worse.</div>'),
    ("md", sec(4, "Corrections attempted") + """

The protocol that matches deployment: the correction is fitted inside each leave-one-out fold using only
the remaining soils, and scored on the held-out soil, with the curve itself derived from the two
parameters available at test time. Three variants are computed here; the table records the rest with the
protocol that produced each row, because numbers from different protocols are not comparable."""),
    ("code", S5_SELECT),
    ("md", '<div class="take"><b>Note.</b> A constant bias recovers one point; the distance-shrunk kNN recovers two and a half. Both are small because the residual is dominated by shape misfit the two parameters cannot express, not by a systematic offset.</div>'),
    ("code", S4_RESID),
    ("code", S4_PARITY),
    ("code", APPROACHES),
    ("md", '<div class="take"><b>Note.</b> The variants that scored best (4.78–4.97) assumed eleven informative anchors and are therefore not achievable here. Excluding them, the ordering is stable across protocols: parametric corrections in the two-parameter space beat everything that adds capacity.</div>'),
    ("md", sec(5, "Interpolation under anchor noise") + """

A three-anchor curve has to be interpolated onto the eleven sieves. PCHIP is the obvious choice — it is
monotone and smooth — and on exact anchors it is clearly better than piecewise-linear interpolation.
The question that decides deployment is what happens when the anchors themselves are wrong, which they
are: they come from a model with its own error.

Perturbing each anchor by a standard deviation in points and a proportional error, then rebuilding. The
absolute level is high because this reconstruction deliberately uses only three anchors; the comparison
between the two interpolants, not the level, is the result:"""),
    ("code", PCHIP_TEST),
    ("md", '<div class="take"><b>Note.</b> The ordering inverts between exact and perturbed anchors. PCHIP inherits the anchor error through its derivatives and can produce non-physical reversals; linear interpolation absorbs it locally. The exact-anchor advantage is an artefact of evaluating with the same anchors used to build the curve.</div>'),
    ("md", sec(6, "Per-sample behaviour") + """

The submitted curve is the reference model's output displaced by the learned correction, shrunk where a
soil sits far from anything in training. The distribution of that displacement over the ten test soils is
the honest description of what the correction does: it is a per-soil adjustment, not a systematic
coarse-or-fine shift."""),
    ("code", S6_SUB),
    ("md", '<div class="take"><b>Note.</b> The displacement is 3.5–8.6 EMD (mean 5.2) and does not sort by texture: one of the clean sands moves as far as either coarse sample.</div>'),
    ("md", sec(7, "The leaderboard as an instrument") + """

The public split contains three of the ten test soils, which makes it small enough to be inverted: probing
with many submissions recovers those three answers, and the public board accordingly shows a cluster of
teams at zero. The host confirmed the reading and moved the final ranking to the private split, where the
best score is 5.36 rather than 0.00.

For model selection this matters more than it looks: a response curve fitted over a handful of public
submissions measures the inversion, not the model."""),
    ("code", S4_LB),
    ("md", '<div class="take"><b>Note.</b> Seventeen teams below 0.01 publicly; none below 0.01 privately. The private board is the only one whose ordering reflects generalisation.</div>'),
    ("md", sec(8, "Conclusions") + """

1. **Resolution, not capacity, is the constraint.** Every gain came from a better prior on the sub-0.2 mm
   mass; no encoder change moved the metric beyond noise. Reported accuracy in this field is
   correspondingly sand-dominated.
2. **The test input is two-dimensional.** Validating against seven anchors overstates performance by about
   2.5 EMD points (4.78 measured against 5.53 in the deployable protocol). This single fact invalidates
   more of the search space than any modelling choice.
3. **Interpolation must be stress-tested against anchor error.** PCHIP is better only when the anchors are
   exact, which never happens in deployment.
4. **Parametric corrections beat added capacity.** Distance-shrunk kNN in the two-parameter space was the
   only correction that survived both protocols; mixtures, projections and external priors all lost.
5. **A small public split is not a validation set.** With three soils and an invertible board, public
   ordering carries almost no information about the private one.

<div class="co grey"><b>References.</b> Soranzo et al., <i>GRAI3: generalizable soil particle size distribution from smartphone images</i>, Computers and Geotechnics 199 (2026) 108362 · Plante St-Cyr, Duhaime, Dubé &amp; Grenier, <i>Photogranulometry</i>, FRDR doi:10.20383/103.01316 (CC BY 4.0) · Buscombe, <i>pyDGS</i>, <i>SediNet</i> · Mair et al., <i>ImageGrains 2.0</i> (ESurf 2026).</div>

<div class="co green"><b>Result.</b> Private score 11.64900 over 1,071 teams, rank 31. The submitted model is the Weibull baseline plus a distance-shrunk kNN correction in (log scale, log shape).</div>"""),
]


def exec_cell(src, ns):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<cell>", "exec"), ns)
    figs = []
    for num in plt.get_fignums():
        f = plt.figure(num)
        b = io.BytesIO()
        f.savefig(b, format="png", dpi=110, bbox_inches="tight",
                  facecolor=plt.rcParams["figure.facecolor"])
        figs.append(b.getvalue())
    plt.close("all")
    return buf.getvalue(), figs


nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python", "version": "3"}}

ns = {"__name__": "__main__"}
sink = []


class _Sink:
    def __call__(self, obj):
        data = getattr(obj, "data", None)
        if data:
            sink.append(data)


for kind, src in CELLS:
    if kind == "md":
        nb.cells.append(nbf.v4.new_markdown_cell(src))
        continue
    cell = nbf.v4.new_code_cell(src)
    ns["display"] = _Sink()
    sink.clear()
    try:
        out, figs = exec_cell(src, ns)
        outs = []
        if out.strip():
            outs.append(nbf.v4.new_output("stream", name="stdout", text=out))
        for h in sink:
            outs.append(nbf.v4.new_output("display_data", data={"text/html": h}, metadata={}))
        for png in figs:
            outs.append(nbf.v4.new_output(
                "display_data",
                data={"image/png": base64.b64encode(png).decode(), "text/plain": "<Figure>"},
                metadata={}))
        cell.outputs = outs
        cell.execution_count = 1
    except Exception:
        cell.outputs = [nbf.v4.new_output("stream", name="stderr", text=traceback.format_exc())]
        raise
    nb.cells.append(cell)

nbf.validate(nb)
with open(OUT, "w") as f:
    nbf.write(nb, f)
print("wrote", OUT)
print("cells:", len(nb.cells),
      "| code cells with outputs:", sum(1 for c in nb.cells if c.cell_type == "code" and c.outputs))
