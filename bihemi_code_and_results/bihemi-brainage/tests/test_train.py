import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)

import models as M  # noqa: E402
import prep_openbhb as P  # noqa: E402
import train as T  # noqa: E402
from fake_openbhb import make_fake  # noqa: E402

torch.set_num_threads(2)


def test_model_shapes_and_params():
    torch.manual_seed(0)
    b = M.build_model("baseline", 30.0).eval()
    h = M.build_model("bihemi", 30.0).eval()
    x = torch.rand(2, 1, 60, 73, 61)
    a, l, r = b(x)
    assert a.shape == (2,) and l is None and r is None
    a, l, r = h(x)
    assert a.shape == l.shape == r.shape == (2,)
    nb, nh = M.count_params(b), M.count_params(h)
    print("params", nb, nh)
    assert 33.0e6 < nb < 33.3e6
    assert nh - nb == (1024 * 256 + 256) + (256 + 1) + (512 + 1) - (512 + 1)


def test_bihemi_mirror_symmetry():
    torch.manual_seed(0)
    h = M.build_model("bihemi", 0.0).eval()
    x = torch.rand(2, 1, 60, 73, 61)
    xm = torch.flip(x, dims=[2])                   # mirror the whole brain
    with torch.no_grad():
        a, l, r = h(x)
        am, lm, rm = h(xm)
    assert torch.allclose(a, am, atol=1e-4)
    assert torch.allclose(l, rm, atol=1e-4) and torch.allclose(r, lm, atol=1e-4)


def test_bihemi_halves_are_independent_per_hemisphere():
    """Changing only voxels 0-29 (low half) must change only the low-half hemisphere output."""
    torch.manual_seed(0)
    h = M.BiHemi(0.0, low_is_right=True).eval()
    x = torch.rand(1, 1, 60, 73, 61)
    x2 = x.clone()
    x2[:, :, :30] = torch.rand(1, 1, 30, 73, 61)
    with torch.no_grad():
        _, l1, r1 = h(torch.cat([x, x]))
        _, l2, r2 = h(torch.cat([x2, x2]))
    assert torch.allclose(l1, l2, atol=1e-5)          # left = high half, untouched
    assert not torch.allclose(r1, r2, atol=1e-5)      # right = low half, changed


def test_mean_age_init():
    b = M.build_model("baseline", 42.0).eval()
    with torch.no_grad():
        a, _, _ = b(torch.zeros(2, 1, 60, 73, 61))
    assert torch.allclose(a, torch.full((2,), 42.0), atol=1e-4)


def test_loss_definition():
    y = torch.tensor([10.0, 20.0])

    class Fake(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([12.0, 20.0]), torch.tensor([10.0, 24.0]), torch.tensor([16.0, 20.0])
    loss = T.forward_loss(Fake(), None, y, 0.5, False, torch.device("cpu"))
    # L1(age)=1 ; L1(left)=2 ; L1(right)=3 ; 1 + 0.5*mean(2,3) = 2.25
    assert abs(loss.item() - 2.25) < 1e-6


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    fake = tmp / "hf"
    make_fake(str(fake), n_train=40, n_val=12)
    root = tmp / "drive"
    P.CHUNK = 16
    src = P.LocalSource(str(fake))
    P.quick_check(str(root), src, n_scans=8)
    P.download_all(str(root), src, workers=2)
    P.finalize(str(root), work_dir=str(tmp / "work"))
    return tmp, root


def test_smoke_run(prepared):
    tmp, root = prepared
    s = T.main(["--run", "1", "--root", str(root), "--cache", str(tmp / "cache"), "--smoke",
                "--max_batches", "2", "--batch", "4"])
    assert os.path.exists(root / "smoke" / "preds" / "run1.csv")
    assert not os.path.exists(root / "runs.csv")          # smoke never touches real results
    assert s["epochs_run"] == 2


def test_bihemi_run_resume_and_outputs(prepared):
    tmp, root = prepared
    args = ["--run", "3", "--root", str(root), "--cache", str(tmp / "cache"), "--batch", "8",
            "--max_batches", "2"]
    s1 = T.main(args + ["--epochs", "2"])
    h1 = pd.read_csv(root / "runs" / "run3" / "history.csv")
    assert len(h1) == 2
    s2 = T.main(args + ["--epochs", "3"])                  # resumes at epoch 3, does not restart
    h2 = pd.read_csv(root / "runs" / "run3" / "history.csv")
    assert h2.epoch.tolist() == [1, 2, 3]
    assert h2.iloc[:2].equals(h1)
    pr = pd.read_csv(root / "preds" / "run3.csv", dtype={"subject_id": str})
    assert list(pr.columns) == ["subject_id", "age", "pred_age", "pred_left", "pred_right", "group", "site"]
    assert len(pr) == 12 and pr[["pred_age", "pred_left", "pred_right"]].notna().all().all()
    assert set(pr.group) == {"internal", "external"}
    splits = pd.read_csv(root / "data" / "splits.csv", dtype={"subject_id": str})
    assert set(pr.subject_id) == set(splits[splits.set == "test"].subject_id)
    runs = pd.read_csv(root / "runs.csv")
    assert runs.run.tolist() == [3] and runs.epochs_run.iloc[0] == 3
    assert "mean_left_minus_right" in runs.columns
    # different settings on an existing run must refuse instead of silently mixing
    with pytest.raises(RuntimeError, match="different settings"):
        T.main(args + ["--epochs", "3", "--lr", "0.001"])
    # run 1 adds a second row; re-running run 3 replaces (not duplicates) its row
    T.main(["--run", "1", "--root", str(root), "--cache", str(tmp / "cache"), "--batch", "8",
            "--max_batches", "1", "--epochs", "1"])
    T.main(args + ["--epochs", "3"])
    runs = pd.read_csv(root / "runs.csv")
    assert runs.run.tolist() == [1, 3]
    b = pd.read_csv(root / "preds" / "run1.csv")
    assert b.pred_left.isna().all()


def test_early_stopping_and_25pct(prepared):
    tmp, root = prepared
    s = T.main(["--run", "2", "--root", str(root), "--cache", str(tmp / "cache"), "--batch", "4",
                "--epochs", "30", "--patience", "1", "--lr", "0.05", "--max_batches", "1"])
    splits = pd.read_csv(root / "data" / "splits.csv")
    assert s["n_train"] == int(splits.in_25.sum())
    assert s["epochs_run"] < 30                       # stopped early
    assert s["epochs_run"] - s["best_epoch"] == 1


def test_run_presets():
    a = T.parse_args(["--run", "4", "--root", "x"])
    assert (a.model, a.train_frac) == ("bihemi", 0.25)
    with pytest.raises(SystemExit):
        T.parse_args(["--run", "1", "--root", "x", "--model", "bihemi"])
    with pytest.raises(SystemExit):
        T.parse_args(["--run", "6", "--root", "x"])
    a = T.parse_args(["--run", "6", "--root", "x", "--model", "bihemi", "--train_frac", "1.0"])
    assert a.model == "bihemi"


def test_learns_on_tiny_set():
    """Sanity: a few Adam steps on 4 scans reduce the training loss."""
    torch.manual_seed(0)
    m = M.build_model("baseline", 40.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.rand(4, 1, 60, 73, 61)
    y = torch.tensor([10.0, 30.0, 50.0, 70.0])
    losses = []
    for _ in range(12):
        loss = T.forward_loss(m, x, y, 0.5, False, torch.device("cpu"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
