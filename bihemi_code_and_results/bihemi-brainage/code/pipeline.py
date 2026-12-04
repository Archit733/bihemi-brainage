"""
pipeline.py - the steps the Colab notebooks call, so no notebook repeats any code.

    import pipeline
    root = pipeline.setup(data_dir, results_dir)                 # link data, check GPU
    pipeline.run_from_manifest([21, 23, 51], root, results_dir)  # train, then copy results
    pipeline.plot_curves([21, 23, 51], results_dir)
    pipeline.export_zip(root, results_dir)                       # everything incl. checkpoints

Every run is defined by one row of results_manifest.csv (run, label, model, train_frac, seed,
aux_weight); the training settings themselves live in train.py.
"""
import os
import shutil
import zipfile

import pandas as pd

import train

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "..", "results_manifest.csv")
RESULT_FILES = ("history.csv", "log.txt", "best.pt", "weights_fp16.pt")


def setup(data_dir, results_dir, work_dir="/content/work", need_gpu=True):
    """Make a local working folder that points at the prepared data; return its path."""
    if not os.path.exists(os.path.join(data_dir, "data", "prep_report.json")):
        raise FileNotFoundError(f"{data_dir}/data/prep_report.json not found: run notebook 01 first")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    link = os.path.join(work_dir, "data")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(data_dir, "data")), link)
    if need_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU. Runtime > Change runtime type > T4 GPU, then run again.")
        print("GPU:", torch.cuda.get_device_name(0))
    return work_dir


def manifest(path=MANIFEST):
    return pd.read_csv(path).set_index("run")


def copy_results(run, root, results_dir):
    """Copy one finished run (predictions, history, log, checkpoints, its runs.csv row) to results_dir."""
    os.makedirs(os.path.join(results_dir, "preds"), exist_ok=True)
    for f in (f"run{run}.csv", f"run{run}_val.csv"):
        shutil.copy(os.path.join(root, "preds", f), os.path.join(results_dir, "preds", f))
    src, dst = os.path.join(root, "runs", f"run{run}"), os.path.join(results_dir, "runs", f"run{run}")
    os.makedirs(dst, exist_ok=True)
    for f in RESULT_FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    new = pd.read_csv(os.path.join(root, "runs.csv"))
    new = new[new.run == run]
    out = os.path.join(results_dir, "runs.csv")
    old = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    if len(old):
        old = old[old.run != run]
    pd.concat([old, new]).sort_values("run").to_csv(out, index=False)


def is_done(run, results_dir):
    return os.path.exists(os.path.join(results_dir, "runs", f"run{run}", "weights_fp16.pt"))


def run_from_manifest(runs, root, results_dir, extra_args=(), manifest_path=MANIFEST):
    """Train each listed run (skipping finished ones) and copy its results right away."""
    man = manifest(manifest_path)
    for run in runs:
        if is_done(run, results_dir):
            print(f"run {run}: already finished in {results_dir}, skipping")
            continue
        r = man.loc[run]
        train.main(["--run", str(run), "--model", r.model, "--train_frac", str(r.train_frac),
                    "--seed", str(r.seed), "--aux_weight", str(r.aux_weight), "--root", root] + list(extra_args))
        copy_results(run, root, results_dir)
        print(f"run {run} saved to {results_dir}", flush=True)


def plot_curves(runs, results_dir, manifest_path=MANIFEST):
    import matplotlib.pyplot as plt
    man = manifest(manifest_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    for run in runs:
        f = os.path.join(results_dir, "runs", f"run{run}", "history.csv")
        if os.path.exists(f):
            h = pd.read_csv(f)
            ax.plot(h.epoch, h.val_mae, label=f"run {run}: {man.loc[run].label}, seed {man.loc[run].seed}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MAE (years)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def export_zip(root, results_dir, name="bihemi_all_results.zip", repo_dir=os.path.dirname(HERE)):
    """One self-contained package: the whole repository (code, notebooks, tests, manifest, README) plus
    every run's predictions, histories, logs and ALL checkpoints (*.pt). Unzip it and the notebooks run
    as they are, without cloning.

        bihemi-brainage/   the repository
        results/           RESULTS folder: preds/, runs/run<N>/{history.csv, log.txt, best.pt, weights_fp16.pt}, tables
        work/runs/         the training folder: also last.pt (resume checkpoints)
    """
    out = os.path.join(results_dir, name)
    skip_dirs = {"__pycache__", ".git", ".pytest_cache", ".ipynb_checkpoints", "data"}
    n_pt = 0
    with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED) as z:
        for base, arc in ((repo_dir, "bihemi-brainage"), (results_dir, "results"), (root, "work")):
            for d, dirs, files in os.walk(base):
                dirs[:] = [x for x in dirs if x not in skip_dirs]
                for f in files:
                    if f == name or f.endswith((".part", ".npy", ".zip")):
                        continue
                    z.write(os.path.join(d, f), os.path.join(arc, os.path.relpath(os.path.join(d, f), base)))
                    n_pt += f.endswith(".pt")
    os.replace(out + ".part", out)
    print(f"wrote {out}: {n_pt} checkpoint files, {os.path.getsize(out) / 1e9:.2f} GB")
    return out


def dataset_overview(data_dir):
    """Age histogram per split and training scans per site (the Dataset slide picture)."""
    import matplotlib.pyplot as plt
    s = pd.read_csv(os.path.join(data_dir, "data", "splits.csv"), dtype={"subject_id": str, "site": str})
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, g in [("train", s[s.set == "train"]), ("val", s[s.set == "val"]),
                    ("test internal", s[(s.set == "test") & (s.group == "internal")]),
                    ("test external", s[(s.set == "test") & (s.group == "external")])]:
        ax[0].hist(g.age, bins=range(5, 91, 3), histtype="step", lw=1.5, label=f"{name} (n={len(g)})")
    ax[0].set_xlabel("age (years)"); ax[0].set_ylabel("scans"); ax[0].legend(); ax[0].set_title("Age distribution")
    tr = s[s.source == "train"].site.value_counts()
    ax[1].bar(range(len(tr)), tr.values); ax[1].set_xlabel("site (sorted)"); ax[1].set_ylabel("training scans")
    ax[1].set_title(f"{len(tr)} training sites")
    fig.tight_layout()
    fig.savefig(os.path.join(data_dir, "data", "dataset_overview.png"), dpi=130)
    return fig
