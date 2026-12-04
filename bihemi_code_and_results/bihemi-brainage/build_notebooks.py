"""Builds the three Colab notebooks. They hold only settings and calls: all code lives in code/
and is imported from a clone of this repository, so nothing is written twice."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


SETUP = '''
# Mount Drive, then use the repository at REPO_DIR (an unzipped copy, or a clone made here only if missing).
import os, sys, subprocess
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Not on Colab: test mode")
REPO_DIR = os.environ.get("BIHEMI_REPO_DIR", REPO_DIR)
if not os.path.exists(os.path.join(REPO_DIR, "code", "train.py")):
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
sys.path.insert(0, os.path.join(REPO_DIR, "code"))
print("code from", REPO_DIR)
'''


def notebook(cells, gpu=False):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["colab"] = {"provenance": []}
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    if gpu:
        nb.metadata["accelerator"] = "GPU"
    return nb


nb1 = notebook([
    md("""
# 01 · Prepare OpenBHB (run once, CPU runtime, about 30–60 min)

Downloads the OpenBHB grey-matter (VBM) maps from HuggingFace, applies the baseline's grey-matter mask, drops
the midline slice and average-pools 2× to 60×73×61 (3 mm). Writes to `DATA/data/`: `vbm_ds2.npy` (3,984 scans,
float16), `splits.csv` (train / val / test, internal / external, 25 % subset), `prep_report.json` and check
pictures. Re-running is safe: finished work is detected and skipped; after a disconnect, run all again.
"""),
    code('''
# ===== SETTINGS =====
REPO_DIR = "/content/drive/MyDrive/bihemi-brainage"           # repository folder (unzipped); cloned only if missing
REPO_URL = "https://github.com/Archit733/bihemi-brainage"     # used only for that clone
DATA = "/content/drive/MyDrive/bihemi"                       # data lands in DATA/data/
HF_TOKEN = ""                                                # optional HuggingFace read token
'''),
    code(SETUP + '''
# HuggingFace's "Xet" downloader stalls on Colab; plain HTTP is fast.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "hf_xet"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel", "huggingface_hub"], check=True)
os.environ["HF_HUB_DISABLE_XET"] = "1"; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import prep_openbhb as P, pipeline
'''),
    md("### Step A · quick check: file list, ages, shape, left-right orientation"),
    code('P.quick_check(DATA, P.make_source(token=HF_TOKEN or None))'),
    md("### Step B · download and shrink every scan (resumable)"),
    code('P.download_all(DATA, P.make_source(token=HF_TOKEN or None), workers=16)'),
    md("### Step C · join, split, final checks, save"),
    code('report = P.finalize(DATA)\npipeline.dataset_overview(DATA);'),
])

nb2 = notebook([
    md("""
# 02 · Train the reported runs

Each run is one row of `results_manifest.csv` (model, data fraction, seed, hemisphere-loss weight); the
training settings are in `code/train.py`, identical for every run. Set `RUNS`, then Runtime → Run all on a
**T4 GPU**. About 15–25 min per 100 % run (ResNet-10 models about 12 min, 25 % runs 6–8 min). Each finished
run (predictions, history, log, `best.pt`, `weights_fp16.pt`) is copied to `RESULTS` at once; after a
disconnect, run all again: finished runs are skipped, an interrupted one resumes from its last epoch.
"""),
    code('''
# ===== SETTINGS =====
REPO_DIR = "/content/drive/MyDrive/bihemi-brainage"           # repository folder (unzipped); cloned only if missing
REPO_URL = "https://github.com/Archit733/bihemi-brainage"     # used only for that clone
DATA = "/content/drive/MyDrive/bihemi"                       # folder with data/ from notebook 01
RESULTS = "/content/drive/MyDrive/bihemi_results"            # predictions, logs and checkpoints go here
RUNS = [21, 23, 51]                                          # run numbers from results_manifest.csv
'''),
    code(SETUP + '''
import pipeline
ROOT = pipeline.setup(DATA, RESULTS, need_gpu=not os.environ.get("BIHEMI_TEST"))
EXTRA = os.environ.get("BIHEMI_TEST_ARGS", "").split()   # empty on Colab
pipeline.manifest()
'''),
    code('pipeline.run_from_manifest(RUNS, ROOT, RESULTS, EXTRA)'),
    code('pipeline.plot_curves(RUNS, RESULTS);'),
    md("### Optional · one zip of everything (predictions, logs, all checkpoints, code)"),
    code('pipeline.export_zip(ROOT, RESULTS)'),
], gpu=True)

nb3 = notebook([
    md("""
# 03 · Results table and significance tests (CPU, about 1 min)

Mean ± SD over seeds of the test MAE (all / internal / external sites) for every run in
`results_manifest.csv` that has finished, and a paired bootstrap test of each model against the baseline
trained on the same data. Writes `results_table.csv`, `significance.csv`, `results_per_run.csv` to `RESULTS`.
"""),
    code('''
# ===== SETTINGS =====
REPO_DIR = "/content/drive/MyDrive/bihemi-brainage"           # repository folder; cloned only if missing
REPO_URL = "https://github.com/Archit733/bihemi-brainage"
RESULTS = "/content/drive/MyDrive/bihemi_results"
'''),
    code(SETUP + '''
import summarize
table, sig = summarize.main(["--results", RESULTS])
'''),
])

os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
for name, nb in (("01_prepare_openbhb", nb1), ("02_train", nb2), ("03_results", nb3)):
    nbf.write(nb, os.path.join(HERE, "notebooks", f"{name}.ipynb"))
print("written")
