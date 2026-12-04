# Changes to code/train.py (instability fix)

Only `code/train.py` changed. `models.py`, `resnet3d.py` and the data are untouched.

## What changed (3 small edits)
1. New option `--precise_bn N` (default 0 = off, so old runs behave exactly as before).
2. New function `recalib_bn()`: before each validation, it resets every BatchNorm layer's
   running mean/variance and recomputes them over N training batches (cumulative average,
   no weight updates).
3. In the epoch loop, `recalib_bn()` is called right before validation when `--precise_bn` > 0.

Why: validation MAE was jumping by several years between epochs (median jump 1.3–2.9,
max up to 19 years) while training loss was smooth. The cause was stale BatchNorm running
statistics. Recomputing them makes validation (and so best-epoch choice) stable.
Applied identically to the baseline and Bi-Hemi.

## Commands used for the reported runs (Colab, T4)
```
python train.py --run <N> --model <baseline|bihemi> --train_frac <1.0|0.25> \
    --seed <2026|2027> --patience 20 --precise_bn 20 --root <project folder>
```
| run | model | data | seed |
|----|----|----|----|
| 21 | baseline | 100% | 2026 |
| 23 | bihemi | 100% | 2026 |
| 22 | baseline | 25% | 2026 |
| 24 | bihemi | 25% | 2026 |
| 31 | baseline | 100% | 2027 |
| 33 | bihemi | 100% | 2027 |
| 32 | baseline | 25% | 2027 |
| 34 | bihemi | 25% | 2027 |

All other settings unchanged: Adam 1e-4 (x0.9 every 10 epochs), weight decay 5e-5,
batch 32, up to 60 epochs, mixed precision, no augmentation.

## colab_cell.txt
The single Colab cell that was actually run: it applies the same 3 edits to train.py
on the Colab machine, prints the old runs' validation-jump statistics, trains the 8 runs
and copies results to My Drive/bihemi_results. Once train.py is committed, it is no
longer needed (just call train.main with the arguments above).
