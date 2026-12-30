# Data availability

Only anonymized 3D skeleton coordinates and the stability annotation are released (separate download, linked from the README). No videos, clinical records, diagnoses, sex, subject identifiers or subject-to-fold tables are released, to protect participant privacy under the study's ethics approval. Clinical variables are reported only in aggregate in the paper.

## Public package

```
skeletons.npz   one array per clip, shape (T, 150), keys clip_0001 ... clip_0370 (float32, padding removed)
labels.csv      clip_id, stability (0 = stable, 1 = unstable; majority vote of 11 raters),
                split_p1, split_p2, split_p3 (train / val / test in each of the three partitions)
cv5_splits.csv  clip_id, then 50 columns r00_f1 ... r09_f5: the role (train / val / test) of each clip in fold f of repetition r
                of the subject-level stratified five-fold cross-validation used for the results in the paper
```

Each row of an array is one frame in the NTU-style layout read by the SkateFormer feeder (2 bodies x 25 joints x 3 coordinates); the second body is padding for single-person clips. Clip ids are random. Within each partition all clips of one person share the same split, so the partitions can be used directly without leakage.

## What the analysis scripts need

The scripts in `scripts/` that relate stability to sarcopenia need subject-level information that is not released. They are provided so that the computation can be inspected, not as a one-command reproduction. `make_public_package.py` documents how the public package was built from the private files. The scripts expect, under `--root` (default `data/`): `csvs/clips.csv`, `npz_row_to_clip.csv`, `skateformer/data/sarcopenia/<partition folders>/partitionN.npz`, and predictions under `results/`.

Contact the authors for questions about access.
