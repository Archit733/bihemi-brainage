"""
summarize.py - results table and significance tests from the saved test predictions.

  python summarize.py --results <folder with preds/run<N>.csv> --manifest results_manifest.csv

For every (model label, training fraction) it reports the number of seeds and the mean and
standard deviation over seeds of the test MAE (all / internal / external sites). Each model is then
compared with the baseline trained on the same data fraction with a paired bootstrap over test
subjects: per subject, the absolute error is averaged over that model's seeds, and the subjects
are resampled 10,000 times. Reported: mean gain (baseline MAE - model MAE, positive = model better),
95% interval, the one-sided p-value for "no gain", and in how many matching seeds the model won.
Only runs listed in the manifest are used; runs whose prediction file is missing are skipped.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

GROUPS = ("all", "internal", "external")


def load(results, manifest):
    man = pd.read_csv(manifest)
    rows, preds = [], {}
    for r in man.itertuples():
        f = os.path.join(results, "preds", f"run{r.run}.csv")
        if not os.path.exists(f):
            print(f"skipping run {r.run} ({r.label}, seed {r.seed}): {f} not found", file=sys.stderr)
            continue
        p = pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)
        p["abs_err"] = (p.pred_age - p.age).abs()
        preds[r.run] = p
        d = r._asdict()
        d["mae_all"] = p.abs_err.mean()
        for g in GROUPS[1:]:
            d[f"mae_{g}"] = p.abs_err[p.group == g].mean()
        rows.append(d)
    if not rows:
        sys.exit("no prediction files found")
    ids = {tuple(p.subject_id) for p in preds.values()}
    if len(ids) != 1:
        sys.exit("prediction files do not cover the same test subjects")
    return pd.DataFrame(rows), preds


def table(runs):
    out = []
    for (frac, label), g in runs.groupby(["train_frac", "label"], sort=False):
        d = {"train_frac": frac, "model": label, "seeds": len(g)}
        for k in GROUPS:
            v = g[f"mae_{k}"]
            d[f"{k}_mean"] = v.mean()
            d[f"{k}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        out.append(d)
    return pd.DataFrame(out)


def bootstrap(runs, preds, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for frac, gf in runs.groupby("train_frac", sort=False):
        base = gf[gf.model == "baseline"]
        if base.empty:
            continue
        group = preds[base.run.iloc[0]].group.to_numpy()
        e_base = np.mean([preds[r].abs_err.to_numpy() for r in base.run], axis=0)
        for label, g in gf[gf.model != "baseline"].groupby("label", sort=False):
            e = np.mean([preds[r].abs_err.to_numpy() for r in g.run], axis=0)
            seeds_won = sum(
                preds[r].abs_err.mean() < preds[b].abs_err.mean()
                for r, s in zip(g.run, g.seed) for b in base.run[base.seed == s])
            seeds_matched = int(sum((base.seed == s).sum() for s in g.seed))
            for k in GROUPS:
                m = np.ones(len(e), bool) if k == "all" else group == k
                diff = e_base[m] - e[m]
                idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
                boot = diff[idx].mean(axis=1)
                out.append({"train_frac": frac, "model": label, "subjects": k, "n": int(m.sum()),
                            "gain": diff.mean(), "ci_low": np.percentile(boot, 2.5),
                            "ci_high": np.percentile(boot, 97.5), "p_no_gain": float((boot <= 0).mean()),
                            "seeds_won": f"{seeds_won}/{seeds_matched}"})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "..", "results_manifest.csv"))
    ap.add_argument("--out", default=None, help="folder for results_table.csv and significance.csv")
    a = ap.parse_args(argv)
    runs, preds = load(a.results, a.manifest)
    t, b = table(runs), bootstrap(runs, preds)
    pd.set_option("display.width", 200)
    print("\nTest MAE in years (mean and SD over seeds)\n")
    print(t.round(3).to_string(index=False))
    print("\nGain over the baseline trained on the same data (paired bootstrap, 10,000 resamples)\n")
    print(b.round(3).to_string(index=False))
    out = a.out or a.results
    t.to_csv(os.path.join(out, "results_table.csv"), index=False)
    b.to_csv(os.path.join(out, "significance.csv"), index=False)
    runs.to_csv(os.path.join(out, "results_per_run.csv"), index=False)
    return t, b


if __name__ == "__main__":
    main()
