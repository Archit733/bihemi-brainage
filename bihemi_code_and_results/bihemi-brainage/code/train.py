"""
train.py - one training script for every run, so the baseline and Bi-Hemi are trained identically.

  python train.py --run 1 --root /content/drive/MyDrive/bihemi

Models: baseline (Barbano et al. ResNet-18 + Linear), bihemi, bihemi_xattn (see models.py).
Preset runs:  1 baseline 100%   2 baseline 25%   3 bi-hemi 100%   4 bi-hemi 25%
       (any other run number needs --model and --train_frac; the reported runs are listed in README.md)

Fixed settings (same for every run): Adam lr 1e-4, x0.9 every 10 epochs, weight decay 5e-5,
batch 32, up to 60 epochs, early stopping on validation MAE with patience 20, BatchNorm statistics
recomputed over 20 training batches before every validation (--precise_bn 20), mixed precision on GPU,
no augmentation (so no left-right flip). Loss: L1 on age; the Bi-Hemi models add
--aux_weight * mean(L1(left), L1(right)) with aux_weight 0.5.
(The first exploratory runs 1-4 and 11-14 used --patience 10 --precise_bn 0.)

Writes (inside --root):
  runs/run<N>/last.pt      checkpoint after every epoch (resume after a disconnect)
  runs/run<N>/best.pt      best weights by validation MAE (float32, with optimiser-free state)
  runs/run<N>/weights_fp16.pt  the same best weights in float16, small enough to share
  runs/run<N>/history.csv  per-epoch log;  runs/run<N>/log.txt  full printed log
  preds/run<N>.csv         test predictions: subject_id, age, pred_age, pred_left, pred_right, group, site
  preds/run<N>_val.csv     same for the validation set
  runs.csv                 one summary row per run (re-running a run replaces its row)
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import MODEL_NAMES, build_model, count_params

RUNS = {1: ("baseline", 1.0), 2: ("baseline", 0.25), 3: ("bihemi", 1.0), 4: ("bihemi", 0.25)}
DS_SHAPE = (60, 73, 61)
_LOG = None


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG:
        with open(_LOG, "a") as f:
            f.write(line + "\n")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--root", required=True, help="project folder on Drive (contains data/)")
    p.add_argument("--model", choices=list(MODEL_NAMES))
    p.add_argument("--train_frac", type=float, choices=[1.0, 0.25])
    p.add_argument("--cache", default="/content/cache", help="fast local copy of the data")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--precise_bn", type=int, default=20,
                   help="recompute BatchNorm statistics over N training batches before each validation (0 = off)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=10)
    p.add_argument("--lr_gamma", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=5e-5)
    p.add_argument("--aux_weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--smoke", action="store_true", help="2 epochs x 5 batches into <root>/smoke only")
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--fresh", action="store_true", help="delete this run's checkpoints first")
    a = p.parse_args(argv)
    if a.run in RUNS:
        m, fr = RUNS[a.run]
        if a.model not in (None, m) or a.train_frac not in (None, fr):
            p.error(f"run {a.run} is fixed as {m} with train_frac {fr}")
        a.model, a.train_frac = m, fr
    elif a.model is None or a.train_frac is None:
        p.error("for this run number give --model and --train_frac")
    if a.smoke:
        a.epochs, a.max_batches, a.fresh = 2, a.max_batches or 5, True
    return a


# ----------------------------------------------------------------------------- data
def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_data(root, cache):
    data_dir = os.path.join(root, "data")
    report = json.load(open(os.path.join(data_dir, "prep_report.json")))
    splits = pd.read_csv(os.path.join(data_dir, "splits.csv"), dtype={"subject_id": str, "site": str})
    splits["in_25"] = splits["in_25"].astype(str).str.lower().eq("true")
    src = os.path.join(data_dir, report["array"])
    os.makedirs(cache, exist_ok=True)
    local = os.path.join(cache, report["array"])
    for attempt in range(2):
        if not os.path.exists(local) or os.path.getsize(local) != os.path.getsize(src):
            log("copying data from Drive to the Colab disk ...")
            shutil.copyfile(src, local + ".part")
            os.replace(local + ".part", local)
        if sha256(local) == report["array_sha256"]:
            break
        os.remove(local)
        if attempt == 1:
            raise RuntimeError("data file checksum does not match prep_report.json; re-run notebook 01 finalize")
    x = np.load(local)
    if x.ndim != 4 or x.shape[0] != len(splits) or x.dtype != np.float16 or x.shape[1] % 2:
        raise RuntimeError(f"data shape {x.shape} {x.dtype} does not match splits.csv ({len(splits)} rows)")
    if tuple(x.shape[1:]) != DS_SHAPE:
        log(f"note: input size {tuple(x.shape[1:])} (not the default 2x size {DS_SHAPE})")
    if not (splits["row"].to_numpy() == np.arange(len(splits))).all():
        raise RuntimeError("splits.csv rows are out of order")
    return x, splits, report


def batches(idx, bs, rng=None, train=False):
    if rng is not None:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        if train and len(b) < 2:      # BatchNorm cannot train on a single scan
            continue
        yield b


# ----------------------------------------------------------------------------- train / eval
def forward_loss(model, x, y, aux_weight, use_amp, dev):
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
        age, left, right = model(x)
    loss = F.l1_loss(age.float(), y)
    if left is not None:
        loss = loss + aux_weight * 0.5 * (F.l1_loss(left.float(), y) + F.l1_loss(right.float(), y))
    return loss


@torch.no_grad()
def predict(model, X, ages, idx, dev, use_amp, bs=64):
    model.eval()
    outs = {"age": [], "left": [], "right": []}
    for b in batches(idx, bs):
        bi = torch.as_tensor(np.array(b), device=X.device)
        x = X[bi].to(dev, non_blocking=True).float().unsqueeze(1)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            a, l, r = model(x)
        outs["age"].append(a.float().cpu())
        if l is not None:
            outs["left"].append(l.float().cpu())
            outs["right"].append(r.float().cpu())
    res = {k: (torch.cat(v).numpy() if v else None) for k, v in outs.items()}
    return res


@torch.no_grad()
def recalib_bn(model, X, idx, dev, use_amp, bs, n_batches, seed):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    moms = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    rng = np.random.default_rng(seed + 7)
    for k, b in enumerate(batches(idx, bs, rng=rng, train=True)):
        if k >= n_batches:
            break
        bi = torch.as_tensor(np.array(b), device=X.device)
        x = X[bi].to(dev, non_blocking=True).float().unsqueeze(1)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            model(x)
    for m, mo in zip(bns, moms):
        m.momentum = mo
    model.eval()


def metrics(y, p):
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    e = p - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "mean_error": float(e.mean()),
            "bias_corr": float(np.corrcoef(e, y)[0, 1]) if len(y) > 2 and e.std() > 0 else float("nan")}


def atomic_save(obj, path):
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def main(argv=None):
    global _LOG
    a = parse_args(argv)
    t_start = time.time()
    out_root = os.path.join(a.root, "smoke") if a.smoke else a.root
    run_dir = os.path.join(out_root, "runs", f"run{a.run}")
    if a.fresh and os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(out_root, "preds"), exist_ok=True)
    _LOG = os.path.join(run_dir, "log.txt")

    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda" and not a.no_amp
    torch.backends.cudnn.benchmark = True
    log(f"run {a.run}: model={a.model} train_frac={a.train_frac} device={dev}"
        f"{' (' + torch.cuda.get_device_name(0) + ')' if dev.type == 'cuda' else ''} amp={use_amp}"
        f"{' SMOKE TEST' if a.smoke else ''}")

    x_np, splits, report = load_data(a.root, a.cache)
    X = torch.from_numpy(x_np)
    if dev.type == "cuda":
        X = X.to(dev)             # whole dataset on the GPU as float16 (about 2 GB)
    ages = torch.tensor(splits["age"].to_numpy(), dtype=torch.float32, device=dev)
    sel = (splits.set == "train") & (splits.in_25 if a.train_frac == 0.25 else True)
    tr_idx = splits.loc[sel, "row"].to_numpy()
    va_idx = splits.loc[splits.set == "val", "row"].to_numpy()
    te_idx = splits.loc[splits.set == "test", "row"].to_numpy()
    mean_age = float(splits.loc[sel, "age"].mean())
    log(f"scans: train {len(tr_idx)}, val {len(va_idx)}, test {len(te_idx)}; mean train age {mean_age:.2f}")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = build_model(a.model, mean_age, low_is_right=report["low_index_is_right"],
                        in_shape=tuple(x_np.shape[1:])).to(dev)
    n_params = count_params(model)
    log(f"parameters: {n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_step, gamma=a.lr_gamma)
    GradScaler = getattr(torch.amp, "GradScaler", None)
    scaler = GradScaler("cuda", enabled=use_amp) if GradScaler else torch.cuda.amp.GradScaler(enabled=use_amp)

    config = {k: getattr(a, k) for k in ("run", "model", "train_frac", "batch", "lr", "lr_step", "lr_gamma",
                                         "wd", "aux_weight", "seed", "patience")}
    config["data_sha256"] = report["array_sha256"]
    last_p, best_p = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    start_epoch, best_mae, best_epoch, history, stopped_early = 1, float("inf"), 0, [], False
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        if ck["config"] != config:
            raise RuntimeError(f"{last_p} was made with different settings:\n{ck['config']}\nvs\n{config}\n"
                               "Use --fresh to start this run again.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_mae, best_epoch = ck["epoch"] + 1, ck["best_mae"], ck["best_epoch"]
        history, stopped_early = ck["history"], ck["stopped_early"]
        if os.path.exists(best_p):
            bk = torch.load(best_p, map_location="cpu", weights_only=False)
            if bk["val_mae"] < best_mae:        # best.pt was written just before a disconnect
                best_mae, best_epoch = bk["val_mae"], bk["epoch"]
        log(f"RESUMING after epoch {ck['epoch']} (best val MAE {best_mae:.3f} at epoch {best_epoch})")

    n_batches = sum(1 for _ in batches(tr_idx, a.batch, train=True))
    if a.max_batches:
        n_batches = min(n_batches, a.max_batches)
    epoch = start_epoch - 1
    for epoch in range(start_epoch, a.epochs + 1):
        if stopped_early:
            break
        t0 = time.time()
        model.train()
        rng = np.random.default_rng(a.seed * 1000 + epoch)
        tot, cnt = 0.0, 0
        for bi, b in enumerate(batches(tr_idx, a.batch, rng=rng, train=True)):
            if a.max_batches and bi >= a.max_batches:
                break
            ib = torch.as_tensor(np.array(b), device=X.device)
            x = X[ib].to(dev, non_blocking=True).float().unsqueeze(1)
            y = ages[torch.as_tensor(np.array(b), device=dev)]
            loss = forward_loss(model, x, y, a.aux_weight, use_amp, dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}, batch {bi}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(b)
            cnt += len(b)
        lr_used = opt.param_groups[0]["lr"]
        sched.step()
        if a.precise_bn:
            recalib_bn(model, X, tr_idx, dev, use_amp, a.batch, a.precise_bn, a.seed * 1000 + epoch)
        va = predict(model, X, ages, va_idx, dev, use_amp)
        val_mae = metrics(splits.age.to_numpy()[va_idx], va["age"])["mae"]
        improved = val_mae < best_mae - 1e-6
        if improved:
            best_mae, best_epoch = val_mae, epoch
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae,
                         "config": config, "model_name": a.model,
                         "low_index_is_right": report["low_index_is_right"], "mean_age": mean_age}, best_p)
        sec = time.time() - t0
        history.append({"epoch": epoch, "train_loss": tot / max(cnt, 1), "val_mae": val_mae, "lr": lr_used,
                        "seconds": round(sec, 1)})
        stopped_early = epoch - best_epoch >= a.patience
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch, "best_mae": best_mae,
                     "best_epoch": best_epoch, "history": history, "stopped_early": stopped_early,
                     "config": config}, last_p)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        log(f"epoch {epoch:3d}/{a.epochs} | train loss {tot / max(cnt, 1):7.3f} | val MAE {val_mae:6.3f}"
            f"{' *best*' if improved else ''} | best {best_mae:.3f} (ep {best_epoch}) | lr {lr_used:.2e} | "
            f"{sec:.0f}s ({n_batches} batches)")
        if stopped_early:
            log(f"early stopping: no improvement for {a.patience} epochs")

    # ---------------------------------------------------------------- final evaluation with best weights
    bk = torch.load(best_p, map_location=dev, weights_only=False)
    model.load_state_dict(bk["model"])
    log(f"evaluating best model (epoch {bk['epoch']}, val MAE {bk['val_mae']:.3f}) on the test set ...")
    rows = {}
    for name, idx in (("test", te_idx), ("val", va_idx)):
        pr = predict(model, X, ages, idx, dev, use_amp)
        s = splits.iloc[idx]
        df = pd.DataFrame({"subject_id": s.subject_id.to_numpy(), "age": s.age.to_numpy(),
                           "pred_age": pr["age"],
                           "pred_left": pr["left"] if pr["left"] is not None else np.nan,
                           "pred_right": pr["right"] if pr["right"] is not None else np.nan,
                           "group": s.group.to_numpy() if name == "test" else "",
                           "site": s.site.to_numpy()})
        fn = f"run{a.run}.csv" if name == "test" else f"run{a.run}_val.csv"
        df.to_csv(os.path.join(out_root, "preds", fn), index=False)
        rows[name] = df
    te = rows["test"]
    m = metrics(te.age, te.pred_age)
    gi, ge = te[te.group == "internal"], te[te.group == "external"]
    summary = {
        "run": a.run, "model": a.model, "train_frac": a.train_frac, "n_train": int(len(tr_idx)),
        "seed": a.seed, "aux_weight": a.aux_weight, "precise_bn": a.precise_bn,
        "patience": a.patience, "params": n_params, "epochs_run": int(history[-1]["epoch"]) if history else 0,
        "best_epoch": int(bk["epoch"]), "val_mae": round(float(bk["val_mae"]), 4),
        "test_mae": round(m["mae"], 4), "test_rmse": round(m["rmse"], 4), "test_r2": round(m["r2"], 4),
        "test_bias_corr": round(m["bias_corr"], 4),
        "mae_internal": round(metrics(gi.age, gi.pred_age)["mae"], 4) if len(gi) else np.nan,
        "mae_external": round(metrics(ge.age, ge.pred_age)["mae"], 4) if len(ge) else np.nan,
        "n_internal": int(len(gi)), "n_external": int(len(ge)),
        "minutes_this_session": round((time.time() - t_start) / 60, 1),
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "data_sha256": report["array_sha256"][:12],
    }
    if a.model != "baseline":
        gap = te.pred_left - te.pred_right
        summary["mean_left_minus_right"] = round(float(gap.mean()), 4)
    runs_csv = os.path.join(out_root, "runs.csv")
    old = pd.read_csv(runs_csv) if os.path.exists(runs_csv) else pd.DataFrame()
    if len(old):
        old = old[old["run"] != a.run]
    new = pd.concat([old, pd.DataFrame([summary])], ignore_index=True).sort_values("run")
    new.to_csv(runs_csv + ".part", index=False)
    os.replace(runs_csv + ".part", runs_csv)
    log("RESULT " + json.dumps(summary))
    # small shareable checkpoint: best weights in float16 (about 67 MB) + what is needed to rebuild the model
    torch.save({"model": {k: (v.half() if v.is_floating_point() else v) for k, v in bk["model"].items()},
                "model_name": a.model, "epoch": bk["epoch"], "val_mae": bk["val_mae"], "mean_age": mean_age,
                "low_index_is_right": report["low_index_is_right"], "in_shape": list(x_np.shape[1:]),
                "config": config}, os.path.join(run_dir, "weights_fp16.pt"))
    log(f"saved preds/run{a.run}.csv, a row in runs.csv and runs/run{a.run}/weights_fp16.pt")
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
