# Bi-Hemispheric ResNet-18 for Brain-Age Prediction on OpenBHB

DL course project (Plaksha, MS AI) — Archit Bhatia and Palak Oza.
Baseline: Barbano et al., *Robust brain age estimation from structural MRI with contrastive learning*
(arXiv 2507.01794); code: EIDOSLAB/contrastive-brain-age-prediction (MIT).

## Idea
The baseline treats the brain as one block of voxels. Bi-Hemi builds in that the brain has two
near-mirror halves:

| | Baseline (Barbano et al., L1) | Bi-Hemi | Bi-Hemi + cross-attention |
|---|---|---|---|
| input | whole brain | split at the midline, one half mirrored | same as Bi-Hemi |
| encoder | ResNet-18 | the same ResNet-18, **shared** by both hemispheres | same, plus cross-hemisphere attention after layer 2 |
| fusion | — | `[fL + fR, |fL − fR|]` → 1024→256→1 MLP (ReLU, dropout 0.3) | same |
| outputs | age | age + left-hemisphere age + right-hemisphere age | same |
| loss | L1(age) | L1(age) + 0.5 · mean(L1(left), L1(right)) | same |
| parameters | 33.16 M | 33.42 M | 33.53 M |

The ResNet-18 encoder (`code/resnet3d.py`) is copied unchanged from the baseline repository, so any
difference comes from the hemisphere design, not a bigger network. Mirroring the whole brain gives the
same predicted age and swaps the left/right ages (tested in `tests/`).

## What is here
| path | what |
|---|---|
| `notebooks/01_prepare_openbhb.ipynb` | download OpenBHB VBM from HuggingFace, checks, split, 2× downsampling → Drive (CPU) |
| `notebooks/02_train.ipynb` | settings + calls only: train any runs from `results_manifest.csv` (T4 GPU), copy results and checkpoints, optional zip |
| `notebooks/03_results.ipynb` | results table (mean ± SD over seeds) and paired bootstrap tests (CPU) |
| `results_manifest.csv` | every reported run: run number, model, data fraction, seed, hemisphere-loss weight |
| `code/prep_openbhb.py` | data preparation |
| `code/train.py` | one training script for every run |
| `code/models.py` | one registry of 5 models: `baseline`, `bihemi`, `bihemi_xattn` and their ResNet-10 versions |
| `code/resnet3d.py` | ResNet-18 copied unchanged from the baseline repo (MIT, see `THIRD_PARTY_LICENSE`) |
| `code/summarize.py` | results table and significance tests from the saved predictions |
| `code/pipeline.py` | the steps the notebooks call: setup, run from the manifest, copy results, plots, export zip |
| `tests/` | pytest suite on synthetic OpenBHB-shaped data (`python -m pytest tests`) |
| `build_notebooks.py` | regenerates the notebooks from `code/` (the notebooks embed exactly this code) |

## Data
OpenBHB (public): 3,227 training and 757 validation CAT12 grey-matter maps (MNI, 1.5 mm, 121×145×121).
* **test set** = all 757 OpenBHB validation scans: 362 internal (sites seen in training), 395 external (unseen sites)
* **validation** (early stopping only) = 1 in 10 training scans (323), by site then age; **train** = the rest (2,904)
* **25 % subset** = 1 in 4 of the train set (725 scans), by site then age
* preprocessing: baseline grey-matter mask (TPM > 0.05) → drop midline slice x=60 → pad y,z → 2×2×2 average
  pool → 60×73×61 float16 (3 mm). Indices 0–29 / 30–59 are the two hemispheres (0–29 = subject's right).

## Training settings (identical for every reported run)
Adam lr 1e-4 (×0.9 every 10 epochs), weight decay 5e-5, batch 32, ≤60 epochs, early stopping on
validation MAE with patience 20, BatchNorm running statistics recomputed over 20 training batches before
every validation (`--precise_bn 20`), mixed precision, no augmentation, final bias initialised to the mean
training age. Test predictions come from the epoch with the best validation MAE.

Why `--precise_bn`: without it, validation MAE jumped by several years from one epoch to the next
(median jump 1.3–2.9 years, up to 19) while the training loss was smooth, because BatchNorm's running
statistics lagged behind the weights. Recomputing them makes validation, and therefore the choice of the
best epoch, stable. Applied to all models equally. (Exploratory runs 1–4 and 11–14 were made before this
fix with `--patience 10 --precise_bn 0` and are not reported.)

## Results (test set, MAE in years, 757 held-out scans; lower is better)
100 % training data, mean ± SD over 5 seeds (2026–2030):

| model | params | test MAE | internal | external | R² | beats baseline |
|---|---|---|---|---|---|---|
| Baseline, ResNet-18 (Barbano et al. L1) | 33.2 M | 3.00 ± 0.10 | 2.72 | 3.26 | 0.891 | — |
| Bi-Hemi | 33.4 M | 2.74 ± 0.08 | 2.46 | 3.00 | 0.905 | 5/5 seeds |
| **Bi-Hemi + cross-attention** | 33.5 M | **2.70 ± 0.09** | **2.44** | **2.95** | **0.909** | 5/5 seeds |
| Bi-Hemi + cross-attention, ResNet-10 | 14.7 M | 2.74 ± 0.06 | 2.49 | 2.96 | 0.905 | 5/5 seeds |
| Baseline, ResNet-10 (fairness check, 1 seed) | 14.4 M | 2.84 | 2.64 | 3.02 | 0.900 | — |

Ablation (seeds 2026–2027): baseline 2.96 → split + shared encoder without hemisphere loss 2.93 →
Bi-Hemi 2.76 → + cross-attention 2.69. 25 % data (725 scans, seeds 2026–2027): baseline 3.55, Bi-Hemi 3.44.
Every run is listed in `results_manifest.csv`; `notebooks/03_results.ipynb` rebuilds this table with the paired
bootstrap tests from the saved predictions.

Checkpoints: `best.pt` / `last.pt` for runs 61–96, 121 and 131 are in the separate `checkpoints/run<N>/` folder
(too large for git; attach them to a GitHub Release). Checkpoints of runs 21–52 were lost when Colab recycled the
machine; their predictions and logs are kept, and runs 121 / 131 re-train the two baseline seeds (2026, 2027) with checkpoints.

## How to reproduce
1. `notebooks/01_prepare_openbhb.ipynb` in Colab (CPU runtime), Run all. Data lands in `MyDrive/bihemi/data/`.
2. `notebooks/02_train.ipynb` in Colab (T4 GPU): set `REPO_DIR` (this repository, unzipped on Drive; cloned only if missing) and `RUNS` (run numbers from `results_manifest.csv`), Run all.
   Each finished run is copied to `RESULTS` (predictions, history, log, `weights_fp16.pt`); Run all again after
   a disconnect and finished runs are skipped.
3. `notebooks/03_results.ipynb` (CPU): results table and significance tests.
4. Tests: `pip install torch nibabel pandas matplotlib pytest` then `python -m pytest tests`.

Command line equivalent of one run:
```
python code/train.py --run 51 --model bihemi_xattn --train_frac 1.0 --seed 2026 --root <folder with data/>
```

### Checkpoints
Each run saves `runs/run<N>/weights_fp16.pt` (best weights in float16, about 67 MB) with what is needed
to rebuild the model:
```python
import torch, models
ck = torch.load("weights_fp16.pt", weights_only=False)
m = models.build_model(ck["model_name"], ck["mean_age"], ck["low_index_is_right"], tuple(ck["in_shape"]))
m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
m.eval()   # input: (batch, 1, 60, 73, 61) grey-matter map from prep_openbhb.py; returns (age, left, right)
```

## Differences from the paper's setting (applied to all models equally)
2× downsampled input (3 mm instead of 1.5 mm), ≤60 instead of 300 epochs with early stopping, no training
on the validation scans, mean-age bias initialisation, precise BatchNorm before validation.
