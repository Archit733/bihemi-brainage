"""Builds the two Colab notebooks from the tested .py files (the notebooks embed the exact same code)."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def code_file(name):
    src = open(os.path.join(HERE, "code", name)).read()
    return nbf.v4.new_code_cell(f"%%writefile /content/code/{name}\n" + src)


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


MOUNT = '''
import os, sys, subprocess
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Not on Colab: test mode")
ROOT = os.environ.get("BIHEMI_ROOT", ROOT)          # (only used for offline testing)
os.makedirs(ROOT, exist_ok=True)
os.makedirs("/content/code", exist_ok=True)
assert os.path.isdir(ROOT), f"Drive folder {ROOT} not found"
print("Project folder:", ROOT)
'''

# ------------------------------------------------------------------ notebook 01
nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md("""
# 01 · Prepare OpenBHB (run once, about 30–60 min)

Downloads the OpenBHB grey-matter (VBM) scans from HuggingFace, applies the baseline's grey-matter mask,
shrinks every scan to 60×73×61 (keeping the left-right midline clean), and saves to your Drive:

* `bihemi/data/vbm_ds2.npy` — all 3,984 scans (about 2.1 GB)
* `bihemi/data/splits.csv` — which scan is train / val / test, internal / external, 25 % subset
* `bihemi/data/prep_report.json`, `qc_orientation.png`, `dataset_overview.png`

**Already run once for this project — the data is on Drive. Re-running is safe: it detects the finished data and does nothing.**

**How to run:** Runtime → Run all. A GPU is **not** needed here (use a CPU runtime to save GPU time).
Every check stops with a message starting `*** STOP` if something is wrong — copy that message to Claude.
If Colab disconnects during the download, just Run all again: finished parts are skipped.
"""),
    code('''
# ===== SETTINGS (only change these) =====
ROOT = "/content/drive/MyDrive/bihemi"   # project folder on Drive (shared with Palak)
HF_TOKEN = ""                            # optional: your HuggingFace Read token, avoids rate limits
'''),
    code('''
# HuggingFace's newer "Xet" downloader stalled on Colab (bytes/s); plain HTTP downloads are fast.
import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "hf_xet"])
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
'''),
    code(MOUNT + '''
try:
    import nibabel, huggingface_hub
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "huggingface_hub"], check=True)
'''),
    code_file("prep_openbhb.py"),
    md("### Step A — quick check (2–5 min): file list, ages, shape, left-right orientation"),
    code('''
sys.path.insert(0, "/content/code")
import importlib, prep_openbhb as P
importlib.reload(P)
source = P.make_source(token=HF_TOKEN or None)
qc = P.quick_check(ROOT, source)
from IPython.display import Image, display
display(Image(os.path.join(ROOT, "data", "qc_orientation.png")))
'''),
    md("### Step B — download and shrink every scan (the long part; resumable)"),
    code('''
source = P.make_source(token=HF_TOKEN or None)
P.download_all(ROOT, source, workers=16)
'''),
    md("### Step C — join, split, final checks, save"),
    code('''
report = P.finalize(ROOT)
'''),
    md("### Dataset overview picture (for the Dataset slide)"),
    code('''
import json, pandas as pd, matplotlib.pyplot as plt
s = pd.read_csv(os.path.join(ROOT, "data", "splits.csv"), dtype={"subject_id": str, "site": str})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for name, g in [("train", s[s.set == "train"]), ("val", s[s.set == "val"]),
                ("test internal", s[(s.set == "test") & (s.group == "internal")]),
                ("test external", s[(s.set == "test") & (s.group == "external")])]:
    ax[0].hist(g.age, bins=range(5, 91, 3), histtype="step", lw=1.5, label=f"{name} (n={len(g)})")
ax[0].set_xlabel("age (years)"); ax[0].set_ylabel("scans"); ax[0].legend(); ax[0].set_title("Age distribution")
tr = s[s.source == "train"].site.value_counts()
ax[1].bar(range(len(tr)), tr.values); ax[1].set_xlabel("site (sorted)"); ax[1].set_ylabel("training scans")
ax[1].set_title(f"{len(tr)} training sites")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "data", "dataset_overview.png"), dpi=130); plt.show()
print(json.dumps(report["counts"], indent=2))
print("DONE. Next: notebook 02 (training).")
'''),
]
nb1.metadata["colab"] = {"provenance": []}
nb1.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}

# ------------------------------------------------------------------ notebook 02
nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md("""
# 02 · Train one run (baseline or Bi-Hemi)

| RUN | model | training data | who |
|---|---|---|---|
| 1 | baseline ResNet-18 (Barbano et al.) | 100 % | Archit |
| 2 | baseline ResNet-18 | 25 % | Archit |
| 3 | Bi-Hemi | 100 % | Palak |
| 4 | Bi-Hemi | 25 % | Palak |

**How to run:** Runtime → Change runtime type → **T4 GPU**. Set `RUN` below, then Runtime → Run all.
Keep this tab open while it trains. If Colab disconnects, Run all again — it resumes from the last epoch.
Results go to `bihemi/preds/run<RUN>.csv` and one row in `bihemi/runs.csv`.
Identical settings for every run: Adam 1e-4 (×0.9 every 10 epochs), weight decay 5e-5, batch 32,
≤60 epochs, early stopping patience 10, seed 2026, mixed precision, no augmentation.
"""),
    code('''
# ===== SETTINGS (only change these) =====
RUN = 1                                  # 1, 2 (Archit)  or  3, 4 (Palak)
ROOT = "/content/drive/MyDrive/bihemi"   # project folder on Drive
'''),
    code(MOUNT + '''
import torch
if not torch.cuda.is_available() and not os.environ.get("BIHEMI_TEST"):
    raise RuntimeError("No GPU. Runtime > Change runtime type > T4 GPU, then Run all again.")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (test mode)")
assert os.path.exists(os.path.join(ROOT, "data", "prep_report.json")), "Run notebook 01 first"
'''),
    code_file("resnet3d.py"),
    code_file("models.py"),
    code_file("train.py"),
    md("### Smoke test (about 1–2 min): 2 short epochs, written to `bihemi/smoke/` only"),
    code('''
sys.path.insert(0, "/content/code")
import importlib, models, train
importlib.reload(models); importlib.reload(train)
EXTRA = os.environ.get("BIHEMI_TEST_ARGS", "").split()      # empty on Colab
train.main(["--run", str(RUN), "--root", ROOT, "--smoke"] + EXTRA)
print("SMOKE TEST PASSED")
'''),
    md("### Full run (roughly 20–60 min for 100 %, less for 25 %)"),
    code('''
summary = train.main(["--run", str(RUN), "--root", ROOT] + EXTRA)
'''),
    md("### Learning curve and results table"),
    code('''
import pandas as pd, matplotlib.pyplot as plt
h = pd.read_csv(os.path.join(ROOT, "runs", f"run{RUN}", "history.csv"))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(h.epoch, h.train_loss, label="train loss"); ax.plot(h.epoch, h.val_mae, label="val MAE")
ax.set_xlabel("epoch"); ax.set_ylabel("years"); ax.set_title(f"run {RUN}"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"run{RUN}", "curve.png"), dpi=130); plt.show()
pd.read_csv(os.path.join(ROOT, "runs.csv"))
'''),
]
nb2.metadata["colab"] = {"provenance": []}
nb2.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nb2.metadata["accelerator"] = "GPU"

os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
nbf.write(nb1, os.path.join(HERE, "notebooks", "01_prepare_openbhb.ipynb"))
nbf.write(nb2, os.path.join(HERE, "notebooks", "02_train.ipynb"))
print("written")
