# Helminth Egg Classification from Microscopy Images

A lightweight CNN (137,027 parameters) that classifies single-egg microscopy
images into 11 parasitic egg species. Built as part of Abdulbasit Lukman's ML
portfolio and as groundwork for a possible co-authored parasitology paper.

**Headline result (held-out test, 2,200 images): 90.5% accuracy, macro-F1 0.904.**
Weakest class: *Ascaris lumbricoides* (recall 0.710, F1 0.789). Strongest:
*Taenia* spp. (F1 0.967) and hookworm (F1 0.957).

![Per-class test F1](results/per_class_f1.svg)
![Test confusion matrix](results/confusion_matrix.svg)
![Validation curve](results/training_curve.svg)

## Question
Can a small, CPU-trainable model distinguish helminth egg species in
microscopy images well enough to be a useful component in automated stool
microscopy for deworming programmes? This is classification of single-egg
images — the component a future detector would call on candidate regions.
It is **not a diagnostic device** and makes no patient-level claim.

## Dataset — and an honest switch
First choice was **AI4NTD KK2.0 P1.5** (7,780 Kato-Katz field-of-view images,
16,990 boxed eggs: *Ascaris*, *Trichuris*, hookworm, *S. mansoni*; CC BY-SA 4.0;
https://www.kaggle.com/datasets/peterkward/ai4ntd-p1-5). It requires a Kaggle
account to download, which was not available in the build environment. The
Nigerian Oyibo et al. combined set (Zenodo, CC BY 4.0,
https://doi.org/10.5281/zenodo.13843815) is a single ~36 GB zip, also not
feasible here.

This build therefore uses a Hugging Face parquet mirror
(`EricChan1122/parasite_dataset_classification`, ~125 MB) whose 11 class names
and counts (1,000 images/class) match the **Chula-ParasiteEgg-11** training
set (ICIP 2022 challenge; Anantrasirichai et al., arXiv:2208.06063; IEEE
DataPort DOI 10.21227/vyh8-4h71). The mirror states no licence; the original
dataset licence must be verified on IEEE DataPort before any publication use.
Raw data is downloaded locally and gitignored — never redistributed here.

Consequences of the switch, stated plainly:
- **No *Schistosoma mansoni* class** (present in AI4NTD, absent in Chula-11).
- **Balanced classes** (200 test images/class), unlike field prevalence where
  e.g. *S. mansoni* is ~4% of eggs in AI4NTD P1.5.
- **Single-egg images**, not full Kato-Katz fields of view, so **egg counting
  is future work**, not claimed.

## Methods
- Splits as provided: train 6,600 / validation 2,200 / test 2,200
  (600/200/200 per class). Exact-duplicate check by MD5 image hash:
  **zero overlap** between every pair of splits. Slide/patient grouping is not
  available from the mirror, so near-duplicate leakage from the same smear
  cannot be ruled out (limitation below). For AI4NTD/Oyibo data, splits must
  be by slide/sample.
- Training used a stratified subset of **300 images/class (3,300 total)** for
  CPU feasibility; validation and test used all 2,200 images each.
- Images resized to 64x64; augmentation: flips, 90-degree rotations,
  brightness jitter. Class-weighted cross-entropy with label smoothing
  (weights ~1 here because classes are balanced; included for field data).
- Model: 4-block CNN, 137,027 parameters, dropout 0.35. AdamW, lr 1e-3,
  cosine schedule, batch 64, **14 epochs**, best checkpoint by validation
  macro-F1 (epoch 13). Seed 42. CPU training time ~29 minutes in the build
  environment. Full run config and history: `results/metrics.json`.

## Results (test, 200 images/class)
| Species | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Ascaris lumbricoides | 0.887 | 0.710 | 0.789 | 200 |
| Capillaria philippinensis | 0.885 | 0.925 | 0.905 | 200 |
| Hymenolepis diminuta | 0.951 | 0.970 | 0.960 | 200 |
| Enterobius vermicularis | 0.919 | 0.970 | 0.944 | 200 |
| Fasciolopsis buski | 0.871 | 0.810 | 0.839 | 200 |
| Hookworm | 0.960 | 0.955 | 0.957 | 200 |
| Hymenolepis nana | 0.916 | 0.925 | 0.920 | 200 |
| Opisthorchis viverrini | 0.865 | 0.930 | 0.896 | 200 |
| Paragonimus spp. | 0.792 | 0.915 | 0.849 | 200 |
| Taenia spp. | 0.970 | 0.965 | 0.967 | 200 |
| Trichuris trichiura | 0.957 | 0.880 | 0.917 | 200 |

Accuracy 0.905, macro-F1 0.904, weighted F1 0.904. Validation (best epoch):
accuracy 0.904, macro-F1 0.903 — test and validation agree, no obvious
checkpoint overfitting. *Ascaris* recall (0.710) is the clear weak point;
see the confusion matrix for where those eggs go.

## Limitations
- Not a diagnostic device; single-egg classification only, no detection,
  counting, eggs-per-gram, or patient-level inference.
- Dataset switch (above): no *S. mansoni*, balanced classes, Thai/Southeast-
  Asian species mix, mirror provenance/licence unverified for publication.
- Possible near-duplicate/slide leakage cannot be excluded from mirror splits.
- Domain shift is the known open problem in this field: scanner/microscope/
  phone images differ, and performance on Nigerian lab images is unproven.
- Small model trained on half the training split at 64x64; a pretrained
  backbone, full data and higher resolution should do better.

## Future work (paper route)
Train/validate on AI4NTD P1.5/P3.0 + Oyibo Nigerian set with slide-level
splits; object detection + automated egg counting with count-agreement
(Bland-Altman) vs expert counts; local Nigerian validation images reviewed by
a parasitologist; per-device error analysis.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py --epochs 14 --size 64 --train-per-class 300
```
Downloads data to `data/` (gitignored), writes `results/metrics.json` and SVG
figures. Omit `--train-per-class` to train on all 6,600 training images.

## What I learned
Egg species are separable by a very small CNN, but the errors are not uniform:
*Ascaris* is systematically missed while hookworm/*Taenia* are near-ceiling —
per-class reporting matters more than headline accuracy. Dataset access and
licensing, not modelling, were the binding constraints, and split hygiene
(slide-level, duplicate checks) is where credibility is won or lost.
See `NOTES.md` for plain-language defence notes.
