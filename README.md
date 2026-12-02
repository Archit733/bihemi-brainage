# Bi-Hemispheric ResNet-18 for Brain-Age Prediction on OpenBHB

DL course project (Plaksha, MS AI) — Archit Bhatia and Palak.
Baseline: Barbano et al., *Robust brain age estimation from structural MRI with contrastive learning*
(arXiv 2507.01794); code: EIDOSLAB/contrastive-brain-age-prediction (MIT).

## What is here
| path | what |
|---|---|
| `notebooks/01_prepare_openbhb.ipynb` | download OpenBHB VBM from HuggingFace, checks, split, 2× downsampling → Drive |
| `notebooks/02_train.ipynb` | train one run (set `RUN`), writes predictions and `runs.csv` |
| `code/prep_openbhb.py` | data preparation (same code the notebook writes out) |
| `code/train.py` | one training script for every run |
| `code/models.py` | `Baseline` (ResNet-18 + Linear) and `BiHemi` |
| `code/resnet3d.py` | ResNet-18 copied unchanged from the baseline repo (MIT, see `THIRD_PARTY_LICENSE`) |
| `tests/` | pytest suite on synthetic OpenBHB-shaped data (`python -m pytest tests`) |
| `build_notebooks.py` | regenerates the notebooks from `code/` |

## Data
OpenBHB (public): 3,227 training and 757 validation CAT12 grey-matter maps (MNI, 1.5 mm, 121×145×121).
* test set = all 757 OpenBHB validation scans, labelled internal (sites seen in training) / external (unseen sites)
* validation (early stopping only) = 1 in 10 training scans, by site then age; train = the rest
* 25 % subset = 1 in 4 of the train set, by site then age (seed 2026)
* preprocessing: baseline grey-matter mask (TPM > 0.05) → drop midline slice x=60 → pad y,z → 2×2×2 average
  pool → 60×73×61 float16. Indices 0–29 / 30–59 are the two hemispheres (0–29 = subject's right in MNI).

## Runs (identical training settings)
Adam lr 1e-4 (×0.9 every 10 epochs), weight decay 5e-5, batch 32, ≤60 epochs, early stopping on validation
MAE (patience 10), seed 2026, mixed precision, no augmentation, final bias initialised to the mean training age.

| run | model | train data | seed |
|---|---|---|---|
| 1 / 11 | baseline | 100 % | 2026 / 2027 |
| 2 / 12 | baseline | 25 % | 2026 / 2027 |
| 3 / 13 | Bi-Hemi | 100 % | 2026 / 2027 |
| 4 / 14 | Bi-Hemi | 25 % | 2026 / 2027 |

## Baseline results (test set, 757 scans, MAE in years)
| run | data | seed | test MAE | internal | external | R² |
|---|---|---|---|---|---|---|
| 1 | 100 % | 2026 | 3.21 | 2.90 | 3.49 | 0.881 |
| 11 | 100 % | 2027 | 3.11 | 2.80 | 3.40 | 0.881 |
| 2 | 25 % | 2026 | 3.57 | 3.48 | 3.66 | 0.846 |
| 12 | 25 % | 2027 | 3.79 | 3.51 | 4.04 | 0.803 |

Bi-Hemi results: to be added.

## How to reproduce
1. Open `notebooks/01_prepare_openbhb.ipynb` in Colab (CPU runtime), Run all. Data lands in `MyDrive/bihemi/data/`.
2. Open `notebooks/02_train.ipynb` in Colab (T4 GPU), set `RUN`, Run all. Seed-2027 runs: see the notebook's
   instructions (`train.main([... "--seed", "2027"])`).
3. Tests: `pip install torch nibabel pandas matplotlib pytest` then `python -m pytest tests`.

Differences from the paper's setting (applied to both models equally): 2× downsampled input, 60 instead of
300 epochs with early stopping, no training on the validation scans, mean-age bias initialisation.
