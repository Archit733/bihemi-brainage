import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)

import prep_openbhb as P  # noqa: E402
from fake_openbhb import make_fake, tpm  # noqa: E402

NIB_AFFINE = np.array([[-1.5, 0, 0, 90], [0, 1.5, 0, -126], [0, 0, 1.5, -72], [0, 0, 0, 1]])


def test_downsample_shape_and_midline():
    mask = np.ones(P.FULL_SHAPE, bool)
    i = np.arange(121)[:, None, None]
    vol = np.broadcast_to(np.abs(i - 60).astype(np.float32) + 1, P.FULL_SHAPE).copy()
    ds = P.downsample(vol, mask)
    assert ds.shape == P.DS_SHAPE and ds.dtype == np.float16
    # symmetric about x=60 -> the mirrored low half equals the high half exactly
    assert np.array_equal(ds[:30][::-1], ds[30:])
    # slice 60 is dropped: pooled x=29 averages x=58,59 ; pooled x=30 averages x=61,62
    v = np.zeros(P.FULL_SHAPE, np.float32)
    v[60] = 100.0
    assert P.downsample(v, mask).max() == 0
    v[:] = 0
    v[59, 10, 10] = 8.0
    d = P.downsample(v, mask)
    assert d[29, 5, 5] == 1.0 and d.sum() == 1.0
    v[:] = 0
    v[61, 10, 10] = 8.0
    assert P.downsample(v, mask)[30, 5, 5] == 1.0
    # last y/z planes are padded with zeros, not dropped
    v[:] = 0
    v[0, 144, 120] = 8.0
    assert P.downsample(v, mask)[0, 72, 60] == 1.0


def test_mask_is_applied():
    mask = tpm() > P.MASK_THR
    vol = np.ones(P.FULL_SHAPE, np.float32)
    ds = P.downsample(vol, mask).astype(np.float64)
    assert abs(ds.sum() * 8 - mask.sum() + mask[60].sum()) < 2


def test_orientation_checks():
    t = tpm()
    good = P.orientation_report(t * 0.9, t, NIB_AFFINE)
    assert good["problems"] == [] and good["low_index_is_right"] is True
    swapped = P.orientation_report(np.ascontiguousarray(t.transpose(2, 1, 0)), t, NIB_AFFINE)
    assert swapped["problems"]
    shifted = P.orientation_report(np.roll(t, 3, axis=0), t, NIB_AFFINE)
    assert shifted["problems"]
    flipped = P.orientation_report(np.ascontiguousarray(t[::-1]), t, NIB_AFFINE)
    assert flipped["low_index_is_right"] is False and flipped["warnings"]


def test_participants_parsing(tmp_path):
    p = tmp_path / "participants.tsv"
    pd.DataFrame({"participant_id": ["sub-001", "002", "002"], "age": ["20.5", "30", "30"],
                  "sex": ["m", "f", "f"], "site": ["3.0", "4", "4"],
                  "split": ["train", "internal_test", "internal_test"]}).to_csv(p, sep="\t", index=False)
    df, cols = P.load_participants(str(p))
    assert df.subject_id.tolist() == ["001", "002"]
    assert df.site.tolist() == ["3", "4"]
    pd.DataFrame({"participant_id": ["1", "1"], "age": ["20", "21"], "site": ["1", "1"]}).to_csv(
        p, sep="\t", index=False)
    with pytest.raises(P.PrepError):
        P.load_participants(str(p))


def test_parse_files():
    files = ["train/derivatives/sub-12/ses-1/sub-12_preproc-cat12vbm_desc-gm_T1w.npy",
             "train/derivatives/sub-12/ses-1/sub-12_preproc-quasiraw_T1w.npy",
             "val/derivatives/sub-5/ses-1/sub-5_preproc-cat12vbm_desc-gm_T1w.npy",
             "train/rawdata/sub-12/ses-1/sub-12_T1w.nii", "participants.tsv"]
    t = P.parse_vbm_files(files)
    assert t.subject_id.tolist() == ["12", "5"] and t.source.tolist() == ["train", "val"]
    with pytest.raises(P.PrepError):
        P.parse_vbm_files(files + ["val/derivatives/sub-12/ses-1/sub-12_preproc-cat12vbm_desc-gm_T1w.npy"])


def _table(n_train=3227, n_val=757, seed=1):
    rng = np.random.default_rng(seed)
    sites_tr = rng.integers(0, 58, n_train).astype(str)
    val_sites = np.where(rng.random(n_val) < 0.48, rng.integers(0, 58, n_val), rng.integers(60, 70, n_val))
    return pd.DataFrame({
        "subject_id": [f"{i:06d}" for i in range(n_train + n_val)],
        "source": ["train"] * n_train + ["val"] * n_val,
        "age": np.r_[rng.uniform(6, 88, n_train), rng.uniform(6, 88, n_val)],
        "sex": "x",
        "site": np.r_[sites_tr, val_sites.astype(str)],
        "split_official": [pd.NA] * (n_train + n_val),
    })


def test_splits():
    t = _table()
    s, meta = P.make_splits(t)
    s2, _ = P.make_splits(t)
    pd.testing.assert_frame_equal(s, s2)                    # deterministic
    assert (s.row == np.arange(len(s))).all()
    assert (s[s.source == "val"].set == "test").all()
    n_tr_src = (s.source == "train").sum()
    assert 0.09 < (s.set == "val").sum() / n_tr_src < 0.11
    assert 0.23 < s.in_25.sum() / (s.set == "train").sum() < 0.27
    assert not s[s.set != "train"].in_25.any()
    test = s[s.set == "test"]
    assert set(test.group) == {"internal", "external"}
    ext_sites = set(test[test.group == "external"].site)
    assert not ext_sites & set(s[s.source == "train"].site)
    assert meta["group_source"].startswith("derived")
    # every training site keeps scans in train; val takes ~10% of each big site
    for site, g in s[s.source == "train"].groupby("site"):
        if len(g) >= 40:
            assert 0.05 < (g.set == "val").mean() < 0.15
    # official labels are used when present
    t["split_official"] = np.where(t.source == "val", np.where(t.site.astype(int) >= 60,
                                                               "external_test", "internal_test"), "train")
    s3, meta3 = P.make_splits(t)
    assert meta3["official_vs_derived_agreement"] == 1.0
    assert (s3.group == s.group).all()


def test_full_pipeline_resume(tmp_path, monkeypatch):
    fake = tmp_path / "hf"
    make_fake(str(fake), n_train=40, n_val=12)
    root = tmp_path / "drive"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(P, "CHUNK", 16)
    src = P.LocalSource(str(fake))
    qc = P.quick_check(str(root), src, n_scans=10)
    assert qc["orientation"]["low_index_is_right"] is True
    assert os.path.exists(root / "data" / "qc_orientation.png")
    assert P.download_all(str(root), src, workers=2, stop_after_chunks=1) is False   # "disconnect"
    assert len(list((root / "data" / "chunks").glob("*.npy"))) == 1
    assert P.download_all(str(root), src, workers=2) is True                          # resumes
    rep = P.finalize(str(root), work_dir=str(tmp_path / "work"))
    x = np.load(root / "data" / "vbm_ds2.npy")
    s = pd.read_csv(root / "data" / "splits.csv", dtype={"subject_id": str})
    assert x.shape == (52, 60, 73, 61) and x.dtype == np.float16
    assert rep["counts"]["test"] == 12 and rep["counts"]["test_internal"] == 6
    assert rep["groups"]["official_vs_derived_agreement"] == 1.0
    assert not (root / "data" / "chunks").exists()
    # row i of the array really is subject i: recompute one scan from scratch
    mask = tpm() > P.MASK_THR
    for i in (0, 17, 51):
        r = s.iloc[i]
        path = fake / r.source / "derivatives" / f"sub-{r.subject_id}" / "ses-1" / \
            f"sub-{r.subject_id}_preproc-cat12vbm_desc-gm_T1w.npy"
        assert np.array_equal(P.downsample(P.load_volume(str(path)), mask), x[i])


def test_quick_check_rejects_rotated_data(tmp_path):
    fake = tmp_path / "hf"
    make_fake(str(fake), n_train=8, n_val=4, transform=lambda v: v.transpose(2, 1, 0))
    root = tmp_path / "drive"
    with pytest.raises(P.PrepError, match="orientation"):
        P.quick_check(str(root), P.LocalSource(str(fake)), n_scans=8)


def test_quick_check_rejects_wrong_counts(tmp_path):
    fake = tmp_path / "hf"
    make_fake(str(fake), n_train=8, n_val=4)
    src = P.LocalSource(str(fake))
    src.expected = {"train": 3227, "val": 757}
    with pytest.raises(P.PrepError, match="counts"):
        P.quick_check(str(tmp_path / "drive"), src, n_scans=4)


def test_derived_groups_without_split_column(tmp_path, monkeypatch):
    fake = tmp_path / "hf"
    make_fake(str(fake), n_train=40, n_val=8, with_split_col=False, id_prefix_in_tsv=True, extra_dim=False)
    root = tmp_path / "drive"
    monkeypatch.setattr(P, "CHUNK", 10)
    src = P.LocalSource(str(fake))
    P.quick_check(str(root), src, n_scans=4)
    P.download_all(str(root), src, workers=2)
    rep = P.finalize(str(root), work_dir=str(tmp_path / "work"))
    assert rep["groups"]["group_source"].startswith("derived")
    assert rep["counts"]["test_internal"] == 4 and rep["counts"]["test_external"] == 4


def test_rerun_after_finish_does_nothing(tmp_path, monkeypatch):
    fake = tmp_path / "hf"
    make_fake(str(fake), n_train=40, n_val=8)
    root = tmp_path / "drive"
    monkeypatch.setattr(P, "CHUNK", 16)
    src = P.LocalSource(str(fake))
    P.quick_check(str(root), src, n_scans=4)
    P.download_all(str(root), src, workers=2)
    rep = P.finalize(str(root), work_dir=str(tmp_path / "work"))
    assert P.already_prepared(str(root))

    class Boom(P.LocalSource):
        def fetch(self, path):
            raise AssertionError("must not download again")
    boom = Boom(str(fake))
    P.quick_check(str(root), boom)
    assert P.download_all(str(root), boom) is True
    assert P.finalize(str(root))["array_sha256"] == rep["array_sha256"]
    assert not (root / "data" / "chunks").exists()
