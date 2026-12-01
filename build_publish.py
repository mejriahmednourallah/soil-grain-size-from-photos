"""Build a standalone copy of the report and publish it as a public Kaggle notebook.

The local notebook reads six CSVs and a 404-entry cache. On Kaggle none of those paths exist, and a
public notebook needs public inputs, so the data is inlined instead: the cache collapses to the ten
per-sample means the notebook actually uses, and the leaderboards to their score columns.
"""
import json
import re
import shutil
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd

ROOT = Path("/home/ahmednour/Desktop/Kaggle/soil")
PUB_DIR = ROOT / "publish"
COLS = ["0.002","0.0063","0.02","0.063","0.2","0.63","2","6.3","20","63","200"]

# ---------------------------------------------------------------- data to inline
train = pd.read_csv(ROOT / "Training_labels_plus2.csv").set_index("sample_id")[COLS].astype(float)
sub = pd.read_csv(ROOT / "sample_submission.csv")
ours = pd.read_csv(ROOT / "submission_2dof_final.csv").set_index("sample_id")[COLS].loc[sub.sample_id]
base = pd.read_csv(ROOT / "submission_routeA.csv").set_index("sample_id")[COLS].loc[sub.sample_id]
priv = pd.read_csv(ROOT / "private_leaderboard.csv")
pub = pd.read_csv(ROOT / "public_leaderboard.csv", encoding="utf-8-sig")
priv.columns = [c.strip().lower() for c in priv.columns]
pub.columns = [c.strip().lower() for c in pub.columns]

cache = np.load(ROOT / "public/grai3_cache.npy", allow_pickle=True)[0]


def sid(x):
    st = re.sub(r"\.(JPG|jpg|jpeg)$", "", x.rsplit("|", 2)[0], flags=re.I)
    i = st.find("HPC_")
    st = st[i:] if i >= 0 else st
    return re.sub(r"\s*\(\d+\)\s*$", "", st).strip().replace("Münster", "Muenster").replace(",", "_")


agg = {}
for k, fr in cache.items():
    agg.setdefault(sid(k), []).append(fr)
fields = {s: {k: round(float(np.mean([x[k] for x in agg[s]])), 4)
              for k in ("Cl", "Si", "Sa", "Gr", "d10", "d30", "d60")} for s in sub.sample_id}

def clean(x):
    """Lone surrogates in a few leaderboard names break pyarrow's string arrays."""
    return str(x).encode("utf-8", "replace").decode("utf-8")


def J(o, **kw):
    """ensure_ascii=False: json's \\udXXX escapes become lone surrogates once parsed as Python source."""
    return json.dumps(o, ensure_ascii=False, **kw)


DATA = f'''
LABELS = {J(train.values.round(2).tolist())}
LABEL_IDS = {J(list(train.index))}
TEST_IDS = {J(list(sub.sample_id))}
OURS_V = {J(ours.values.round(2).tolist())}
BASE_V = {J(base.values.round(2).tolist())}
FIELDS = {J(fields, indent=0)}

TRAIN = pd.DataFrame(LABELS, index=LABEL_IDS, columns=COLS).astype(float)
SUB   = pd.DataFrame({{"sample_id": TEST_IDS}})
OURS  = pd.DataFrame(OURS_V, index=TEST_IDS, columns=COLS)
BASE  = pd.DataFrame(BASE_V, index=TEST_IDS, columns=COLS)
PRIV  = pd.DataFrame({{"rank": {J(priv["rank"].tolist())},
                     "teamname": {J([clean(x) for x in priv["teamname"]])},
                     "score": {J([round(float(v), 5) for v in priv["score"]])}}})
PUB   = pd.DataFrame({{"rank": {J(pub["rank"].astype(int).tolist())},
                     "score": {J([round(float(v), 5) for v in pub["score"]])},
                     "teammemberusernames": {J([clean(x) for x in pub["teammemberusernames"]])}}})
'''

# ---------------------------------------------------------------- rewrite the notebook
nb = nbf.read(ROOT / "soil_grain_size_report.ipynb", as_version=4)

OLD_LOAD = re.compile(
    r'TRAIN = pd\.read_csv.*?PUB\.columns  = \[c\.strip\(\)\.lower\(\) for c in PUB\.columns\]',
    re.S)

old_cache = re.compile(
    r'cache = np\.load\(f"\{ROOT\}/public/grai3_cache\.npy".*?agg\.setdefault\(sid\(k\), \[\]\)\.append\(fr\)',
    re.S)

touched = {"setup": 0, "cache": 0}
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    src = cell.source
    if "TRAIN = pd.read_csv" in src:
        src = OLD_LOAD.sub(lambda m: DATA.strip(), src)
        touched["setup"] += 1
    if "from IPython.display import HTML" in src:
        src = src.replace(
            "    from IPython.display import HTML   # `display` is provided by the kernel, or by the build harness",
            "    from IPython.display import HTML, display")
        src = src.replace(
            "    class HTML:\n        def __init__(self, s): self.data = s",
            "    class HTML:\n        def __init__(self, s): self.data = s\n"
            "    def display(*objs):\n        for o in objs: print(getattr(o, 'data', o))")
    if "grai3_cache.npy" in src:
        src = old_cache.sub(lambda m: "# per-sample means of the published fractions and quantiles, inlined above", src)
        src = src.replace(
            '    frs = agg[s]\n    f = {k: float(np.mean([x[k] for x in frs])) for k in ("Cl","Si","Sa","Gr","d10","d30","d60")}',
            "    f = FIELDS[s]")
        touched["cache"] += 1
    src = src.replace('ROOT = "/home/ahmednour/Desktop/Kaggle/soil"',
                      'ROOT = ""                    # every input is inlined below; nothing is read from disk')
    cell.source = src
    cell.outputs = []          # Kaggle executes on push; stale local outputs would be replaced anyway
    cell.execution_count = None

assert touched == {"setup": 1, "cache": 1}, touched

PUB_DIR.mkdir(exist_ok=True)
nbf.write(nb, PUB_DIR / "soil_grain_size_report.ipynb")

(PUB_DIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ahmednourallah/soil-grain-size-from-photos-approaches",
    "title": "Soil grain size from photos approaches",
    "code_file": "soil_grain_size_report.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": False,
    "enable_gpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "keywords": ["regression", "computer-vision", "earth-science"],
}, indent=2))

# ---- execute the staged copy the way a kernel would, to prove it is self-contained
import contextlib, io, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ns = {"__name__": "__main__"}
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cell.source, "<cell>", "exec"), ns)
    plt.close("all")
print("staged notebook executed cleanly:", len([c for c in nb.cells if c.cell_type == "code"]), "code cells")

print("staged in", PUB_DIR)
print("cells:", len(nb.cells), "| setup rewritten:", touched["setup"], "| cache inlined:", touched["cache"])
