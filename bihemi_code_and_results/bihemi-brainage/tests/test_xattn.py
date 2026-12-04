"""Tests for the cross-attention Bi-Hemi model, precise BatchNorm and the shareable checkpoint."""
import os

import pandas as pd
import torch

from test_train import M, T, prepared  # noqa: F401  (reuses the fake-data fixture)


def test_xattn_symmetry_and_start_equals_bihemi():
    torch.manual_seed(0)
    x = torch.randn(2, 1, 60, 73, 61)
    m = M.build_model("bihemi_xattn", 25.0).eval()
    a, l, r = m(x)
    a2, l2, r2 = m(torch.flip(x, dims=[2]))
    assert torch.allclose(a, a2, atol=1e-5)                       # mirror -> same age
    assert torch.allclose(l, r2, atol=1e-5) and torch.allclose(r, l2, atol=1e-5)   # and swapped hemispheres
    p = M.build_model("bihemi", 25.0).eval()
    p.load_state_dict({k: v for k, v in m.state_dict().items() if k in p.state_dict()})
    assert torch.allclose(p(x)[0], a, atol=1e-5)                   # gate = 0 -> identical to Bi-Hemi
    extra = M.count_params(m) - M.count_params(p)
    assert 50_000 < extra < 200_000


def test_xattn_other_input_size():
    m = M.build_model("bihemi_xattn", 25.0, in_shape=(80, 97, 81)).eval()
    a, _, _ = m(torch.randn(1, 1, 80, 97, 81))
    assert a.shape == (1,)


def test_xattn_run_writes_fp16_checkpoint(prepared):  # noqa: F811
    tmp, root = prepared
    s = T.main(["--run", "51", "--model", "bihemi_xattn", "--train_frac", "1.0", "--root", str(root),
                "--cache", str(tmp / "cache"), "--batch", "8", "--max_batches", "2", "--epochs", "2",
                "--precise_bn", "2"])
    assert "mean_left_minus_right" in s
    ck = torch.load(root / "runs" / "run51" / "weights_fp16.pt", weights_only=False)
    assert ck["model_name"] == "bihemi_xattn" and ck["in_shape"] == [60, 73, 61]
    m = M.build_model(ck["model_name"], ck["mean_age"], ck["low_index_is_right"], tuple(ck["in_shape"]))
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    pr = pd.read_csv(root / "preds" / "run51.csv")
    assert len(pr) == 12 and os.path.exists(root / "runs" / "run51" / "history.csv")


def test_summarize(tmp_path):
    import numpy as np
    import summarize as S
    rng = np.random.default_rng(0)
    n = 40
    base = pd.DataFrame({"subject_id": [f"{i:04d}" for i in range(n)], "age": rng.uniform(6, 80, n),
                         "group": ["internal", "external"] * (n // 2), "site": 0,
                         "pred_left": np.nan, "pred_right": np.nan})
    os.makedirs(tmp_path / "preds")
    rows = []
    for run, model, seed, noise in [(1, "baseline", 1, 4), (2, "baseline", 2, 4), (3, "bihemi", 1, 2), (4, "bihemi", 2, 2)]:
        d = base.copy()
        d["pred_age"] = d.age + rng.normal(0, noise, n)
        d.to_csv(tmp_path / "preds" / f"run{run}.csv", index=False)
        rows.append({"run": run, "label": model, "model": model, "train_frac": 1.0, "seed": seed, "aux_weight": 0.5})
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    t, b = S.main(["--results", str(tmp_path), "--manifest", str(tmp_path / "m.csv")])
    assert t.seeds.tolist() == [2, 2]
    row = b[(b.model == "bihemi") & (b.subjects == "all")].iloc[0]
    assert row.gain > 0 and row.p_no_gain < 0.05 and row.seeds_won == "2/2"


def test_small_models():
    for name in ("baseline_small", "bihemi_xattn_small"):
        m = M.build_model(name, 25.0).eval()
        assert M.count_params(m) < 15_000_000
        a, _, _ = m(torch.randn(1, 1, 60, 73, 61))
        assert a.shape == (1,)


def test_pipeline_runs_skips_and_zips(prepared, tmp_path):  # noqa: F811
    import zipfile
    import pipeline
    tmp, root = prepared
    res = tmp_path / "results"
    work = pipeline.setup(str(root), str(res), work_dir=str(tmp_path / "work"), need_gpu=False)
    extra = ["--device", "cpu", "--max_batches", "1", "--epochs", "1", "--batch", "8",
             "--cache", str(tmp / "cache"), "--precise_bn", "1"]
    pipeline.run_from_manifest([91], work, str(res), extra)
    assert pipeline.is_done(91, str(res)) and (res / "runs" / "run91" / "best.pt").exists()
    pipeline.run_from_manifest([91], work, str(res), extra)        # finished run is skipped
    z = zipfile.ZipFile(pipeline.export_zip(work, str(res)))
    names = z.namelist()
    assert any(n.endswith("best.pt") for n in names) and any(n.startswith("bihemi-brainage/code/") for n in names)
    assert any(n.startswith("bihemi-brainage/notebooks/") for n in names)
    assert not any(n.endswith(".npy") for n in names)
