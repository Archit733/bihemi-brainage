"""Builds a small fake OpenBHB folder laid out like the HuggingFace repo, for testing only."""
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd

MASK = os.path.join(os.path.dirname(__file__), "..", "assets", "cat12vbm_space-MNI152_desc-gm_TPM.nii.gz")


def tpm():
    return np.asarray(nib.load(MASK).get_fdata(), dtype=np.float32)


def make_fake(root, n_train=40, n_val=12, with_split_col=True, transform=None, seed=0,
              id_prefix_in_tsv=False, extra_dim=True):
    rng = np.random.default_rng(seed)
    t = tpm()
    rows = []
    train_sites = [0, 1, 2, 3]
    for src, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            sid = f"{1000 + len(rows):012d}"
            age = float(rng.uniform(6, 88))
            if src == "train":
                site, split = train_sites[i % 4], "train"
            elif i % 2 == 0:
                site, split = train_sites[i % 4], "internal_test"
            else:
                site, split = 10 + i % 2, "external_test"
            vol = t * (1.15 - 0.006 * age) * (1 + 0.02 * site) + rng.normal(0, 0.01, t.shape).astype(np.float32)
            vol = np.clip(vol, 0, None).astype(np.float32)
            if transform is not None:
                vol = np.ascontiguousarray(transform(vol))
            d = os.path.join(root, src, "derivatives", f"sub-{sid}", "ses-1")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"sub-{sid}_preproc-cat12vbm_desc-gm_T1w.npy"),
                    vol[None] if extra_dim else vol)
            # a second modality file that must be ignored
            np.save(os.path.join(d, f"sub-{sid}_preproc-cat12vbm_desc-gm_ROI.npy"), np.zeros((1, 284), np.float32))
            rows.append({"participant_id": ("sub-" if id_prefix_in_tsv else "") + sid, "split": split,
                         "sex": ["male", "female"][i % 2], "age": round(age, 1), "diagnosis": "control",
                         "site": site})
    df = pd.DataFrame(rows)
    if not with_split_col:
        df = df.drop(columns=["split"])
    df.to_csv(os.path.join(root, "participants.tsv"), sep="\t", index=False)
    json.dump({"train": n_train, "val": n_val}, open(os.path.join(root, "_expected.json"), "w"))
    return df
