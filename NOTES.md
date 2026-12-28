# Defence notes — helminth egg classification

Plain-language explanations so Abdul can defend this project if asked.

## Why this project?
Soil-transmitted helminths and schistosomiasis are diagnosed by finding and
identifying parasite eggs in stool microscopy (e.g. Kato-Katz thick smears).
Expert microscopists are scarce, so automated egg identification could support
deworming programmes — if it is validated honestly. This project is a
classification step toward that, not a diagnostic device.

## Why did the dataset change from the original plan?
The first-choice dataset, AI4NTD KK2.0 P1.5 (7,780 Kato-Katz field-of-view
images, 16,990 boxed eggs, CC BY-SA 4.0), is hosted on Kaggle and requires a
Kaggle account to download. The Nigerian Oyibo et al. combined set on Zenodo
is openly licensed (CC BY 4.0) but distributed as a single ~36 GB zip, which
was not feasible in this environment. The build therefore uses a Hugging Face
parquet mirror whose 11 class names and counts (1,000 images per class) match
the Chula-ParasiteEgg-11 training set (ICIP 2022 challenge). That switch has
consequences, stated in the README: no *Schistosoma mansoni* class, balanced
classes unlike field prevalence, and single-egg images rather than full
Kato-Katz fields of view — so egg counting is future work, not claimed here.

## Why classification of single-egg images, not detection?
Detection (finding eggs in a full field of view) is the field-ready task, but
it needs bounding-box data at scale and more compute. Classification answers
the prior question — can a small model tell egg species apart at all? — and is
the component a future detector would call on each candidate region.

## Why a small CNN from scratch?
137k parameters trains on CPU and could run on low-cost hardware, which is
the deployment reality in low-resource labs. The trade-off is accuracy versus
a large pretrained model; the README reports the real number, not a hoped one.

## Split and leakage
The mirror provides train/validation/test splits (6,600/2,200/2,200). We
verified zero exact-duplicate images across splits by MD5 hash. What we cannot
verify from the mirror is slide/patient grouping, so near-duplicate leakage
from the same smear cannot be ruled out — a stated limitation. In the
AI4NTD/Oyibo data, splits must be by slide/sample, never by field of view.

## Class imbalance
This dataset is artificially balanced (200 test images per class), so
class-weighted loss is included but barely binds. Field data is not balanced:
in AI4NTD P1.5, *S. mansoni* is only ~4% of eggs. Per-class precision/recall/F1
are reported precisely so a weak minority class cannot hide inside accuracy.

## What would make this publishable?
(1) Train/validate on AI4NTD + the Nigerian Oyibo set with slide-level splits;
(2) detection + automated egg counting with count-agreement (Bland-Altman)
against expert counts; (3) local validation images from a Nigerian lab,
reviewed by a parasitologist; (4) error analysis by device/site to measure
domain shift. That is the planned co-authored paper route.
