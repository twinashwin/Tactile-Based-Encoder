# A GelSight-specific tactile encoder for material classification

Code for adapting a DINOv2 ViT-S/14 encoder to GelSight imprints and measuring
what that adaptation is worth, on the Touch and Go dataset (Yang et al., 2022).

Published tactile-only results on this dataset keep the encoder frozen and
train only a linear layer. But GelSight frames don't look like the photos these
encoders were trained on: a pixel's colour encodes the slope of the gel, not
the colour of the object. Fine-tuning the encoder on gel images adds
**+9.35 ± 2.03 points** at frame level on a session-disjoint split.

## Results

All figures are the mean over five outer folds of a session-grouped nested
cross-validation, with the standard deviation across folds, unless the fold
count says otherwise. 6,142 presses, 19 material classes, 124 recording
sessions.

### Tactile only

| Readout | Encoder | Session split | Random split |
|---|---|---|---|
| Frame-level linear probe | frozen | 57.28 ± 4.85% | 70.13 ± 0.48% |
| Frame-level linear probe | adapted | **66.63 ± 2.99%** | 75.46% (1 fold) |
| Press-level MLP | frozen | 62.22 ± 0.22% (3 seeds) | — |
| Press-level MLP | adapted | **69.42 ± 3.68%** | 81.85 ± 0.90% |

Adapting the encoder is worth +9.35 ± 2.03 at frame level and +7.20 at press
level, positive on every fold in both cases.

### Visual and visuo-tactile

One decision per press, five folds.

| Configuration | Session split | Macro-F1 | Random split | Macro-F1 |
|---|---|---|---|---|
| Visual only | 85.04 ± 1.82% | 0.723 | 93.08 ± 0.90% | 0.884 |
| Tactile only | 70.15 ± 2.75% | 0.493 | 81.78 ± 1.00% | 0.679 |
| Concatenation | **88.25 ± 1.83%** | 0.749 | 94.16 ± 0.41% | 0.877 |
| Late fusion (w = 0.4–0.5) | 85.14 ± 2.12% | 0.690 | 93.62 ± 0.98% | 0.888 |
| Oracle ceiling | 91.42 ± 2.02% | n/a | 96.17 ± 0.73% | n/a |

Concatenation beats vision alone by +3.21 ± 1.11 on the session split and
+1.07 ± 0.67 on the random split, and wins on all five folds in both. Touch
adds three times as much on the session split, where vision can no longer
recognise individual presses it has already seen.

## The two splits, and why both are reported

**Session-grouped** puts each recording session entirely on one side, so no
session is in both training and test. All the main claims use this split.

**Press-level random** keeps each press together but spreads presses from the
same session across both sides. It's here to show how much leakage inflates
the numbers. It behaves like the original Touch and Go split, where Gungor et
al. (2025) found test frames only 85 frames (about three presses) from a
training frame in the same video.

Splitting the nine frames of each press independently would leak even more
(about 11.6 points above the press-level random split), so it isn't used.

Per-fold accuracy has a standard error of about ±3 to ±4 points, because each
test fold holds only about 12 sessions even though it has ~1,200 presses.
Unpaired differences smaller than that can't be trusted. Paired comparisons
within a fold (frozen vs adapted, vision vs concatenation) are fine, since the
session noise cancels out.

## Pipeline

```
build_index.py          index the dataset, drop "Inconclusive" labels
make_bg_refs.py         per-video background reference frames
finetune_dino.py        adapt the encoder, one per outer fold
extract_features.py     per-press or per-frame descriptors from an encoder
score_ft_features.py    press-level MLP, tuned per fold
frame_probe_grouped.py  frame-level linear probe, encoder k scores fold k
fuse_ft.py              vision, touch, concatenation, late fusion, oracle
fig_nested_cv.py        the cross-validation schematic
```

`nested_cv.py` holds the protocol constants (`OUTER_FOLDS`, `SEED`,
`EXCLUDE`) that every script imports, and `touch_heads.py` holds the shared
feature preprocessing. The `*.sh` scripts run these for each fold and
skip any feature set already on disk, so they can be restarted.

To reproduce the main numbers, run in order:

```bash
cd src
bash grouped_all_folds.sh        # press-level, session split, 5 folds
bash extract_frames_grouped.sh   # per-frame features + frame-level probe
bash run_fuse_v2.sh              # fusion, both splits, 5 folds
```

## Setup

The dataset is not included. Download Touch and Go from
https://touch-and-go.github.io. The dataset location is hardcoded as
`C:/datasets/touch_and_go` in several scripts (`build_index.py`,
`extract_frames.py`, `make_bg_refs.py`, `extract_features.py` and others), so
change it there or pass the matching command-line options. The shell scripts
also hardcode the interpreter as
`C:/dev/tactile-gpu/.venv/Scripts/python.exe`.

```
torch==2.4.1
torch-directml==0.2.5.dev240914
numpy==2.5.3
scikit-learn==1.9.1
pandas==3.0.6
pillow==12.3.0
matplotlib
```

Everything ran on an AMD Radeon RX 6750 XT with `torch-directml`: about 55
frames per second for feature extraction and about 7 images per second for
fine-tuning. On NVIDIA, drop `torch-directml` and use `--device cuda`.

The scikit-learn probes use every core through BLAS. Running one at the same
time as a DirectML extraction dropped extraction from 55 frames per second to
6, so set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` low if they must overlap.

## What is not here

Fine-tuned checkpoints (5.4 GB) and cached feature arrays (several GB) aren't
included; the scripts regenerate them. The
`results/*.json` files are included and contain every number reported above.

## References

Gungor, C., Eppinger, D., & Kovashka, A. (2025). *Towards generalization of
tactile image generation: Reference-free evaluation in a leakage-free setting*
(arXiv:2503.06860).

Oquab, M., et al. (2023). *DINOv2: Learning robust visual features without
supervision* (arXiv:2304.07193).

Yang, F., Ma, C., Zhang, J., Zhu, J., Yuan, W., & Owens, A. (2022). Touch and
Go: Learning from human-collected vision and touch. *Advances in Neural
Information Processing Systems 35, Datasets and Benchmarks Track*.
