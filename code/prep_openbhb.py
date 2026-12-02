"""
prep_openbhb.py - OpenBHB grey-matter (VBM) preparation for the Bi-Hemi brain-age project.

Three steps, run in order from notebook 01:
  quick_check()  list the files, read participants.tsv, download a few scans,
                 check shape and left-right orientation, save a QC picture.
  download_all() download every train/val VBM scan, apply the baseline's grey-matter mask,
                 downsample to 60x73x61 float16, save to Drive in chunks (resumable).
  finalize()     join the chunks into one array, make splits.csv, run final checks,
                 write prep_report.json.

Outputs in <root>/data/:
  vbm_ds2.npy        (N, 60, 73, 61) float16; row i belongs to splits.csv row i
  splits.csv         row, subject_id, source, set, group, in_25, age, sex, site
  prep_report.json   counts, checks, array checksum, hemisphere orientation
  qc_orientation.png picture of one scan and the mean scan with the midline drawn

Downsampling keeps the midline clean: drop the midline slice x=60, pad y and z to even sizes,
2x2x2 average-pool. Low x indices 0-29 then hold one hemisphere and 30-59 the other, and
flipping 0-29 lines up voxel-for-voxel with 30-59.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

REPO_ID = "benoit-dufumier/openBHB"
VBM_PATTERN = re.compile(
    r"^(train|val)/derivatives/(sub-[^/]+)/(?:ses-[^/]+/)?(sub-[^/]+)_preproc-cat12vbm_desc-gm_T1w\.npy$")
FULL_SHAPE = (121, 145, 121)
DS_SHAPE = (60, 73, 61)
MIDLINE = 60
MASK_COMMIT = "099dabfeb82fece8f04a8cd714c9673e0a6b734b"
MASK_URL = ("https://raw.githubusercontent.com/EIDOSLAB/contrastive-brain-age-prediction/"
            f"{MASK_COMMIT}/src/data/masks/cat12vbm_space-MNI152_desc-gm_TPM.nii.gz")
MASK_SHA256 = "b3e1f2394575f3a509d8734ce666bf0daae5cfe0a21f93dc2bdd619e36366c7a"
MASK_THR = 0.05
MASK_VOXELS = 519945
SEED = 2026
VAL_EVERY = 10      # 1 in 10 training subjects -> validation (early stopping only)
SUB_EVERY = 4       # 1 in 4 remaining training subjects -> 25% subset
CHUNK = 256
AGE_RANGE = (5.0, 90.0)
ARRAY_NAME = "vbm_ds2.npy"


class PrepError(RuntimeError):
    pass


def fail(msg):
    raise PrepError("\n\n*** STOP: " + msg + "\n*** Copy this whole message to Claude.\n")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------- sources
class HFSource:
    """Reads OpenBHB from HuggingFace, one file at a time."""
    expected = {"train": 3227, "val": 757}

    def __init__(self, token=None, tmp_dir="/content/hf_tmp"):
        self.token = token or None
        self.tmp_dir = tmp_dir
        os.makedirs(tmp_dir, exist_ok=True)

    def list_files(self):
        from huggingface_hub import HfApi
        try:
            return HfApi().list_repo_files(REPO_ID, repo_type="dataset", token=self.token)
        except Exception as e:  # noqa: BLE001
            _explain_hf_error(e)

    def fetch(self, path):
        from huggingface_hub import hf_hub_download
        last = None
        for attempt in range(8):
            try:
                return hf_hub_download(REPO_ID, path, repo_type="dataset",
                                       local_dir=self.tmp_dir, token=self.token)
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                if name in ("GatedRepoError", "RepositoryNotFoundError", "EntryNotFoundError"):
                    _explain_hf_error(e)
                last = e
                time.sleep(min(60, 2 ** attempt))
        fail(f"download kept failing for {path}: {type(last).__name__}: {last}")

    def release(self, local_path):
        try:
            os.remove(local_path)
        except OSError:
            pass


def _explain_hf_error(e):
    name = type(e).__name__
    if name == "GatedRepoError":
        fail("HuggingFace says this dataset needs you to accept its terms. Log in on huggingface.co, "
             "open datasets/benoit-dufumier/openBHB, click agree, then put your Read token in HF_TOKEN "
             "and run again.")
    fail(f"HuggingFace error {name}: {e}")


class LocalSource:
    """Same interface, reading a folder laid out like the HuggingFace repo (used for testing)."""

    def __init__(self, root):
        self.root = root
        p = os.path.join(root, "_expected.json")
        self.expected = json.load(open(p)) if os.path.exists(p) else None

    def list_files(self):
        out = []
        for d, _, files in os.walk(self.root):
            for f in files:
                out.append(os.path.relpath(os.path.join(d, f), self.root).replace(os.sep, "/"))
        return sorted(out)

    def fetch(self, path):
        return os.path.join(self.root, path)

    def release(self, local_path):
        pass


def make_source(token=None, tmp_dir="/content/hf_tmp"):
    fake = os.environ.get("BIHEMI_FAKE_SOURCE")
    if fake:
        log(f"TEST MODE: reading fake data from {fake}")
        return LocalSource(fake)
    return HFSource(token=token, tmp_dir=tmp_dir)


# ----------------------------------------------------------------------------- tables
def parse_vbm_files(paths):
    rows = []
    for p in paths:
        m = VBM_PATTERN.match(p)
        if m:
            src, d_sub, f_sub = m.group(1), m.group(2), m.group(3)
            if d_sub != f_sub:
                fail(f"folder and file name disagree: {p}")
            rows.append((d_sub[len("sub-"):], src, p))
    t = pd.DataFrame(rows, columns=["subject_id", "source", "path"])
    if t.empty:
        fail("no VBM files (..._preproc-cat12vbm_desc-gm_T1w.npy) found in the dataset listing")
    dup = t[t.duplicated(["source", "subject_id"], keep=False)]
    if len(dup):
        fail(f"{len(dup)} duplicate VBM files, e.g. {dup.path.tolist()[:3]}")
    both = set(t[t.source == "train"].subject_id) & set(t[t.source == "val"].subject_id)
    if both:
        fail(f"{len(both)} subjects appear in both train and val, e.g. {sorted(both)[:3]}")
    return t.sort_values(["source", "subject_id"]).reset_index(drop=True)


def _strip_sub(s):
    s = str(s).strip()
    return s[4:] if s.startswith("sub-") else s


def _norm_site(series):
    s = series.astype("string").str.strip()
    s = s.mask(s.isin(["", "nan", "NaN", "n/a", "NA", "None"]))
    num = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() and num[s.notna()].notna().all():
        whole = (num.dropna() % 1 == 0).all()
        if whole:
            return num.map(lambda v: pd.NA if pd.isna(v) else str(int(v))).astype("string")
    return s


def load_participants(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    cols = {c.strip().lower(): c for c in df.columns}
    id_col = cols.get("participant_id") or next((cols[c] for c in cols if c.endswith("id")), None)
    for need, col in (("participant id", id_col), ("age", cols.get("age")), ("site", cols.get("site"))):
        if col is None:
            fail(f"participants.tsv has no {need} column. Columns: {list(df.columns)}")
    out = pd.DataFrame({
        "subject_id": df[id_col].map(_strip_sub),
        "age": pd.to_numeric(df[cols["age"]], errors="coerce"),
        "sex": df[cols["sex"]].astype("string").str.strip() if "sex" in cols else pd.NA,
        "site": _norm_site(df[cols["site"]]),
        "split_official": df[cols["split"]].astype("string").str.strip() if "split" in cols else pd.NA,
    })
    out = out.drop_duplicates()
    clash = out[out.duplicated("subject_id", keep=False)]
    if len(clash):
        fail(f"participants.tsv lists {clash.subject_id.nunique()} subjects more than once with "
             f"different values, e.g. {clash.head(4).to_dict('records')}")
    return out.reset_index(drop=True), list(df.columns)


def merge_metadata(files, participants):
    t = files.merge(participants, on="subject_id", how="left", validate="one_to_one")
    miss = t[t.age.isna()]
    if len(miss):
        fail(f"{len(miss)} scans have no age in participants.tsv, e.g. {miss.subject_id.tolist()[:5]}")
    lo, hi = t.age.min(), t.age.max()
    if lo < AGE_RANGE[0] or hi > AGE_RANGE[1]:
        fail(f"ages run from {lo} to {hi}; OpenBHB should be about 6-88")
    if t[t.source == "train"].site.isna().any():
        fail("some training scans have no site label")
    return t


# ----------------------------------------------------------------------------- mask and volumes
def _sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_mask(data_dir):
    import nibabel as nib
    path = os.path.join(data_dir, "gm_mask.nii.gz")
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(MASK_URL, tmp)
        os.replace(tmp, path)
    if _sha256(path) != MASK_SHA256:
        os.remove(path)
        fail("the downloaded grey-matter mask has the wrong checksum; run the cell again")
    img = nib.load(path)
    tpm = np.asarray(img.get_fdata(), dtype=np.float32)
    aff = img.affine
    if tpm.shape != FULL_SHAPE:
        fail(f"mask shape {tpm.shape}")
    mask = tpm > MASK_THR
    if int(mask.sum()) != MASK_VOXELS:
        fail(f"mask has {int(mask.sum())} voxels, expected {MASK_VOXELS}")
    if not (aff[0, 0] < 0 and abs(abs(aff[0, 0]) - 1.5) < 1e-6 and abs(aff[0, 3] - 90) < 1e-6):
        fail(f"unexpected mask affine {aff.tolist()}")
    return tpm, mask, aff


def load_volume(path):
    a = np.load(path, allow_pickle=False)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.shape != FULL_SHAPE:
        fail(f"{os.path.basename(path)} has shape {a.shape}, expected {FULL_SHAPE}")
    a = np.asarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        fail(f"{os.path.basename(path)} contains NaN or inf")
    return a


def downsample(vol, mask):
    """Mask, drop midline slice x=60, pad y,z to even, 2x average-pool -> (60,73,61) float16."""
    v = np.where(mask, vol, np.float32(0)).astype(np.float32)
    v = np.delete(v, MIDLINE, axis=0)                 # 120,145,121
    v = np.pad(v, ((0, 0), (0, 1), (0, 1)))           # 120,146,122
    v = v.reshape(60, 2, 73, 2, 61, 2).mean(axis=(1, 3, 5))
    return v.astype(np.float16)


def volume_stats(vol, mask):
    total = float(vol.sum())
    inside = float(vol[mask].sum())
    if inside <= 0:
        fail("a scan is empty inside the grey-matter mask")
    return {"mean_in_mask": inside / MASK_VOXELS, "max": float(vol.max()),
            "frac_outside_mask": (total - inside) / total if total > 0 else 0.0}


# ----------------------------------------------------------------------------- orientation
def _corr(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def orientation_report(mean_vol, tpm, affine):
    sym = [_corr(mean_vol, np.flip(mean_vol, k)) for k in range(3)]
    shifts = {}
    for s in range(-3, 4):
        r = np.roll(mean_vol, s, axis=0)
        shifts[s] = _corr(r, np.flip(r, 0))
    best_shift = max(shifts, key=shifts.get)
    w = mean_vol.sum(axis=(1, 2))
    com = float((w * np.arange(w.size)).sum() / w.sum())
    c_tpm = _corr(mean_vol, tpm)
    c_tpm_swapped = _corr(mean_vol, tpm.transpose(2, 1, 0))
    c_tpm_xflip = _corr(mean_vol, tpm[::-1])
    low_is_right = bool(affine[0, 0] < 0)     # index 0 sits at x=+90 mm = subject's right
    note = "data matches the mask's x direction; low x indices = subject's RIGHT hemisphere"
    if c_tpm_xflip > c_tpm + 0.002:
        low_is_right = not low_is_right
        note = "WARNING: data looks mirrored relative to the mask; low x indices = subject's LEFT hemisphere"
    elif abs(c_tpm_xflip - c_tpm) <= 0.002:
        note = "x direction could not be confirmed from the data; following the mask's affine (low = RIGHT)"
    problems, warnings = [], []
    if int(np.argmax(sym)) != 0 or sym[0] < 0.85 or sym[0] - max(sym[1:]) < 0.15:
        problems.append(f"left-right axis is not axis 0 (mirror symmetry per axis = {np.round(sym, 3).tolist()})")
    if c_tpm < 0.7 or c_tpm_swapped > c_tpm:
        problems.append(f"scans do not line up with the baseline's grey-matter mask "
                        f"(corr {c_tpm:.3f}, axes-swapped {c_tpm_swapped:.3f})")
    if abs(best_shift) >= 2:
        problems.append(f"midline is not at slice 60 (best symmetric centre = {MIDLINE - best_shift})")
    elif best_shift != 0:
        warnings.append(f"midline looks closest to slice {MIDLINE - best_shift}; 60 is still used")
    if abs(com - MIDLINE) > 1.5:
        problems.append(f"brain centre along x is at {com:.2f}, not near 60")
    if "WARNING" in note:
        warnings.append(note)
    return {
        "symmetry_per_axis": [round(x, 4) for x in sym],
        "symmetry_by_centre": {str(MIDLINE - s): round(v, 4) for s, v in sorted(shifts.items())},
        "centre_of_mass_x": round(com, 3),
        "corr_with_mask": round(c_tpm, 4),
        "corr_with_mask_axes_swapped": round(c_tpm_swapped, 4),
        "corr_with_mask_x_flipped": round(c_tpm_xflip, 4),
        "low_index_is_right": low_is_right,
        "hemisphere_note": note,
        "problems": problems,
        "warnings": warnings,
    }


def save_qc_picture(vol, mean_vol, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for r, (v, name) in enumerate(((vol, "one scan"), (mean_vol, "mean of checked scans"))):
        views = [("axial (z=60)", v[:, :, 60].T, True), ("coronal (y=72)", v[:, 72, :].T, True),
                 ("sagittal (x=60, midline)", v[60, :, :].T, False)]
        for c, (title, img, draw) in enumerate(views):
            ax[r, c].imshow(img, origin="lower", cmap="gray")
            if draw:
                ax[r, c].axvline(MIDLINE, color="red", lw=0.8)
            ax[r, c].set_title(f"{name}: {title}", fontsize=9)
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
    fig.suptitle("Red line = slice x=60 (should run down the middle). Left of picture = array index 0 "
                 "= subject's right side (radiological view).", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- already done?
def already_prepared(root):
    """True when finalize() has already produced a complete data set on Drive."""
    data_dir = os.path.join(root, "data")
    rp = os.path.join(data_dir, "prep_report.json")
    ap = os.path.join(data_dir, ARRAY_NAME)
    if not (os.path.exists(rp) and os.path.exists(ap) and os.path.exists(os.path.join(data_dir, "splits.csv"))):
        return False
    try:
        rep = json.load(open(rp))
        n = int(np.prod(rep["array_shape"]))
    except Exception:  # noqa: BLE001
        return False
    return os.path.getsize(ap) >= n * 2      # float16 data plus a small header


def _skip_msg():
    log("DATA ALREADY PREPARED on Drive (prep_report.json + vbm_ds2.npy found): nothing to do. "
        "To rebuild from scratch, delete the data folder first.")


# ----------------------------------------------------------------------------- step A
def quick_check(root, source, n_scans=48, allow_count_mismatch=False):
    if already_prepared(root):
        _skip_msg()
        return json.load(open(os.path.join(root, "data", "quick_check.json")))
    data_dir = os.path.join(root, "data")
    os.makedirs(data_dir, exist_ok=True)
    log("listing dataset files ...")
    files = parse_vbm_files(source.list_files())
    counts = files.source.value_counts().to_dict()
    log(f"VBM scans found: train={counts.get('train', 0)}, val={counts.get('val', 0)}")
    if source.expected and counts != source.expected and not allow_count_mismatch:
        fail(f"scan counts {counts} differ from the expected {source.expected}")

    log("reading participants.tsv ...")
    p_local = source.fetch("participants.tsv")
    shutil.copyfile(p_local, os.path.join(data_dir, "participants.tsv"))
    participants, raw_cols = load_participants(os.path.join(data_dir, "participants.tsv"))
    table = merge_metadata(files, participants)
    table.to_csv(os.path.join(data_dir, "file_table.csv"), index=False)

    log("getting the baseline's grey-matter mask ...")
    tpm, mask, aff = get_mask(data_dir)

    train_rows = table[table.source == "train"].reset_index(drop=True)
    pick = np.linspace(0, len(train_rows) - 1, min(n_scans, len(train_rows))).round().astype(int)
    pick = np.unique(pick)
    log(f"downloading {len(pick)} scans for the orientation check ...")
    total = np.zeros(FULL_SHAPE, np.float64)
    first = None
    stats = []
    for i in pick:
        lp = source.fetch(train_rows.path[i])
        try:
            v = load_volume(lp)
            stats.append(volume_stats(v, mask))
            total += v
            if first is None:
                first = v.copy()
        finally:
            source.release(lp)
    mean_vol = (total / len(pick)).astype(np.float32)
    rep = orientation_report(mean_vol, tpm, aff)
    save_qc_picture(first, mean_vol, os.path.join(data_dir, "qc_orientation.png"))

    out = {
        "counts": counts,
        "participants_columns": raw_cols,
        "age_min": float(table.age.min()), "age_max": float(table.age.max()),
        "n_sites_train": int(table[table.source == "train"].site.nunique()),
        "n_checked_scans": int(len(pick)),
        "scan_value_max": float(max(s["max"] for s in stats)),
        "mean_frac_outside_mask": float(np.mean([s["frac_outside_mask"] for s in stats])),
        "orientation": rep,
        "official_split_values": sorted(table.split_official.dropna().unique().tolist()),
    }
    json.dump(out, open(os.path.join(data_dir, "quick_check.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
    if rep["problems"]:
        fail("orientation check failed: " + " | ".join(rep["problems"]))
    for w in rep["warnings"]:
        log("WARNING: " + w)
    log("quick check PASSED. Look at qc_orientation.png, then run the next cell.")
    return out


# ----------------------------------------------------------------------------- step B
def _process_one(source, path, mask):
    lp = source.fetch(path)
    try:
        v = load_volume(lp)
        return downsample(v, mask), volume_stats(v, mask)
    finally:
        source.release(lp)


def download_all(root, source, workers=8, stop_after_chunks=None):
    if already_prepared(root):
        _skip_msg()
        return True
    data_dir = os.path.join(root, "data")
    table_path = os.path.join(data_dir, "file_table.csv")
    if not os.path.exists(os.path.join(data_dir, "quick_check.json")):
        fail("run the quick check cell first")
    table = pd.read_csv(table_path, dtype={"subject_id": str})
    _, mask, _ = get_mask(data_dir)
    chunk_dir = os.path.join(data_dir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    n = len(table)
    n_chunks = (n + CHUNK - 1) // CHUNK
    t0 = time.time()
    done_now = 0
    for ci in range(n_chunks):
        part = table.iloc[ci * CHUNK:(ci + 1) * CHUNK]
        ids = part.subject_id.tolist()
        cpath = os.path.join(chunk_dir, f"chunk_{ci:03d}.npy")
        jpath = os.path.join(chunk_dir, f"chunk_{ci:03d}.json")
        if os.path.exists(cpath) and os.path.exists(jpath):
            try:
                ok = json.load(open(jpath))["subject_id"] == ids
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                log(f"chunk {ci + 1}/{n_chunks} already on Drive, skipping")
                continue
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(lambda p: _process_one(source, p, mask), part.path.tolist()))
        arr = np.stack([r[0] for r in res])
        tmp = cpath + ".part.npy"
        np.save(tmp, arr)
        os.replace(tmp, cpath)
        json.dump({"subject_id": ids, "stats": [r[1] for r in res]}, open(jpath + ".part", "w"))
        os.replace(jpath + ".part", jpath)
        done_now += 1
        el = time.time() - t0
        left = (n_chunks - ci - 1) * el / done_now
        log(f"chunk {ci + 1}/{n_chunks} saved ({len(ids)} scans). elapsed {el / 60:.1f} min, "
            f"about {left / 60:.0f} min left")
        if stop_after_chunks and done_now >= stop_after_chunks:
            log("stopping early (test option)")
            return False
    log("all scans downloaded and downsampled. Run the next cell.")
    return True


# ----------------------------------------------------------------------------- step C
def _systematic_pick(df, every, rng):
    picked = []
    for _, g in df.groupby(df.site.astype(str), sort=True):
        g = g.sort_values(["age", "subject_id"])
        off = int(rng.integers(every))
        picked.extend(g.subject_id.tolist()[off::every])
    return set(picked)


def make_splits(table, seed=SEED):
    """set: test = all OpenBHB val scans; val = 1 in 10 train scans (by site, then age); train = rest.
    in_25: 1 in 4 of the train set (by site, then age). group: internal/external for test scans."""
    t = table.copy().reset_index(drop=True)
    t["row"] = np.arange(len(t))
    rng = np.random.default_rng(seed)
    tr = t[t.source == "train"]
    val_ids = _systematic_pick(tr, VAL_EVERY, rng)
    t["set"] = np.where(t.source == "val", "test", np.where(t.subject_id.isin(val_ids), "val", "train"))
    sub_ids = _systematic_pick(t[t.set == "train"], SUB_EVERY, rng)
    t["in_25"] = (t.set == "train") & t.subject_id.isin(sub_ids)

    train_sites = set(tr.site.dropna().astype(str))
    derived = np.where(t.site.astype(str).isin(train_sites) & t.site.notna(), "internal", "external")
    off = t.split_official.astype("string").str.lower()
    official = np.where(off.str.contains("internal", na=False), "internal",
                        np.where(off.str.contains("external", na=False), "external", ""))
    is_test = (t.set == "test").to_numpy()
    use_official = bool(is_test.any() and (official[is_test] != "").all())
    group = np.where(is_test, official if use_official else derived, "")
    t["group"] = group
    agree = float((official[is_test] == derived[is_test]).mean()) if use_official else None
    cols = ["row", "subject_id", "source", "set", "group", "in_25", "age", "sex", "site"]
    return t[cols], {"group_source": "participants.tsv split column" if use_official
                     else "derived: test site seen in training -> internal",
                     "official_vs_derived_agreement": agree}


def finalize(root, work_dir="/content/prep_work", delete_chunks=True):
    if already_prepared(root):
        _skip_msg()
        return json.load(open(os.path.join(root, "data", "prep_report.json")))
    data_dir = os.path.join(root, "data")
    table = pd.read_csv(os.path.join(data_dir, "file_table.csv"), dtype={"subject_id": str})
    table["site"] = _norm_site(table["site"])
    qc = json.load(open(os.path.join(data_dir, "quick_check.json")))
    chunk_dir = os.path.join(data_dir, "chunks")
    n = len(table)
    n_chunks = (n + CHUNK - 1) // CHUNK
    os.makedirs(work_dir, exist_ok=True)
    local = os.path.join(work_dir, ARRAY_NAME)
    arr = np.lib.format.open_memmap(local, mode="w+", dtype=np.float16, shape=(n,) + DS_SHAPE)
    stats = []
    for ci in range(n_chunks):
        cpath = os.path.join(chunk_dir, f"chunk_{ci:03d}.npy")
        jpath = os.path.join(chunk_dir, f"chunk_{ci:03d}.json")
        if not (os.path.exists(cpath) and os.path.exists(jpath)):
            fail(f"chunk {ci + 1}/{n_chunks} is missing; run the download cell again (it resumes)")
        meta = json.load(open(jpath))
        lo, hi = ci * CHUNK, min(n, (ci + 1) * CHUNK)
        if meta["subject_id"] != table.subject_id.iloc[lo:hi].tolist():
            fail(f"chunk {ci + 1} subjects do not match the file table")
        c = np.load(cpath)
        if c.shape != (hi - lo,) + DS_SHAPE or c.dtype != np.float16:
            fail(f"chunk {ci + 1} has shape {c.shape} / {c.dtype}")
        arr[lo:hi] = c
        stats.extend(meta["stats"])
    arr.flush()
    del arr

    x = np.load(local, mmap_mode="r")
    sums = np.array([float(np.asarray(x[i], np.float32).sum()) for i in range(n)])
    if not np.isfinite(sums).all() or (sums <= 0).any():
        fail(f"{int((~np.isfinite(sums) | (sums <= 0)).sum())} downsampled scans are empty or invalid")
    del x

    splits, gmeta = make_splits(table)
    test = splits[splits.set == "test"]
    n_int, n_ext = int((test.group == "internal").sum()), int((test.group == "external").sum())
    n_src_train = int((splits.source == "train").sum())
    n_val = int((splits.set == "val").sum())
    n_tr = int((splits.set == "train").sum())
    n_25 = int(splits.in_25.sum())
    problems = []
    if n_int + n_ext != len(test):
        problems.append("some test scans have no internal/external label")
    if n_int == 0 or n_ext == 0:
        problems.append(f"internal={n_int}, external={n_ext}: expected both groups")
    def _tol(p, k):     # 2 points, or 3 binomial SDs for small (test) datasets
        return max(0.02, 3 * np.sqrt(p * (1 - p) / max(k, 1)))
    if abs(n_val / n_src_train - 0.10) > _tol(0.10, n_src_train):
        problems.append(f"validation is {n_val / n_src_train:.3f} of training scans, expected about 0.10")
    if abs(n_25 / n_tr - 0.25) > _tol(0.25, n_tr):
        problems.append(f"25% subset is {n_25 / n_tr:.3f} of the train set, expected about 0.25")
    if problems:
        fail(" | ".join(problems))

    mean_in = np.array([s["mean_in_mask"] for s in stats])
    z = (mean_in - mean_in.mean()) / (mean_in.std() + 1e-12)
    outside = np.array([s["frac_outside_mask"] for s in stats])

    log("computing checksum ...")
    sha = _sha256(local)
    drive_arr = os.path.join(data_dir, ARRAY_NAME)
    log("copying the array to Drive (about 2 GB, takes a minute or two) ...")
    shutil.copyfile(local, drive_arr + ".part")
    os.replace(drive_arr + ".part", drive_arr)
    if os.path.getsize(drive_arr) != os.path.getsize(local) or _sha256(drive_arr) != sha:
        fail("the copy on Drive does not match; run this cell again")
    splits.to_csv(os.path.join(data_dir, "splits.csv"), index=False)

    def _ages(s):
        return {"n": int(len(s)), "mean": round(float(s.age.mean()), 2),
                "min": float(s.age.min()), "max": float(s.age.max())}

    report = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "array": ARRAY_NAME, "array_shape": [n] + list(DS_SHAPE), "array_dtype": "float16",
        "array_sha256": sha,
        "downsampling": "mask (TPM>0.05) -> drop x=60 -> pad y,z by 1 at the end -> 2x2x2 mean",
        "low_index_is_right": qc["orientation"]["low_index_is_right"],
        "hemisphere_note": qc["orientation"]["hemisphere_note"],
        "orientation": qc["orientation"],
        "counts": {"train": n_tr, "val": n_val, "test": int(len(test)),
                   "test_internal": n_int, "test_external": n_ext, "train_25pct": n_25},
        "ages": {"train": _ages(splits[splits.set == "train"]), "val": _ages(splits[splits.set == "val"]),
                 "test": _ages(test), "train_25pct": _ages(splits[splits.in_25])},
        "n_sites": {"train": int(splits[splits.set == "train"].site.nunique()),
                    "test_internal": int(test[test.group == "internal"].site.nunique()),
                    "test_external": int(test[test.group == "external"].site.nunique())},
        "sex_counts": {str(k): int(v) for k, v in splits.sex.value_counts(dropna=False).items()},
        "groups": gmeta,
        "qc": {"scans_gm_mean_beyond_4sd": int((np.abs(z) > 4).sum()),
               "scans_over_20pct_gm_outside_mask": int((outside > 0.2).sum()),
               "note": "flags only; no scan is removed (the baseline uses every scan)"},
    }
    json.dump(report, open(os.path.join(data_dir, "prep_report.json"), "w"), indent=2)
    if delete_chunks:
        shutil.rmtree(chunk_dir, ignore_errors=True)
    print(json.dumps({k: report[k] for k in ("counts", "ages", "n_sites", "groups", "qc",
                                            "low_index_is_right")}, indent=2))
    log("DATA READY. Files on Drive: data/vbm_ds2.npy, data/splits.csv, data/prep_report.json")
    return report
