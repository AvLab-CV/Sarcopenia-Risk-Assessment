#!/usr/bin/env python3
"""E1 data builder: subject-level, stratified K-fold cross-validation over ALL 124 subjects, repeated R times.

Why: the manuscript's 3 partitions test only 75 of the 124 subjects (49 never tested). Here every subject is
in the test fold exactly once per repeat. Splits are by SUBJECT (never by clip), stratified by
sarcopenia/normal and by instability rate, so clips of one person never appear in two splits.

It reuses the clip arrays already inside partition1.npz (all 370 clips: x_train + x_val + x_test) and the
verified row->clip table npz_row_to_clip.csv, and writes new data folders in exactly the same format as
skateformer/data/sarcopenia/20251209_1738/ (partitionN.npz with x_/len_/y_ keys, partitionN.csv), so the
existing train.py can run on them unchanged:
    cd skateformer && python train.py --data_dt cv5_rep00 --dt cv5_rep00

Run:  python make_cv_partitions.py [--k 5] [--repeats 10] [--val-subjects 12] [--seed 100]
Output: skateformer/data/sarcopenia/cv5_rep00 ... cv5_rep09  (about 1.1 GB per repeat), cv5_assignments.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--data", default="skateformer/data/sarcopenia/20251209_1738")
ap.add_argument("--out", default="skateformer/data/sarcopenia")
ap.add_argument("--prefix", default="cv5_rep")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--val-subjects", type=int, default=12)
ap.add_argument("--seed", type=int, default=100)
ap.add_argument("--expect-clips", type=int, default=370)
args = ap.parse_args()
ROOT = Path(args.root)

tab = pd.read_csv(ROOT / "npz_row_to_clip.csv")
tab = tab[tab.partition == 1]
D = np.load(ROOT / args.data / "partition1.npz", allow_pickle=True)
order = {"train": 0, "val": 1, "test": 2}
tab = tab.assign(o=tab.split.map(order)).sort_values(["o", "row"]).reset_index(drop=True)
X = np.concatenate([D["x_train"], D["x_val"], D["x_test"]])
L = np.concatenate([D["len_train"], D["len_val"], D["len_test"]])
Y = np.concatenate([D["y_train"], D["y_val"], D["y_test"]])
assert len(tab) == len(X) == args.expect_clips, (len(tab), len(X))
assert (tab.label.to_numpy() == Y.argmax(1)).all(), "labels of table and npz disagree"
print(f"clips: {len(X)}; subjects: {tab.subject.nunique()}")

subj = tab.groupby("subject").agg(key=("key", "first"), n=("label", "size"), unst=("label", "mean")).reset_index()
subj["group"] = np.where(subj.key.str[0] == "1", "sarcopenia", "normal")
print(subj.group.value_counts().to_dict())


clips_csv = pd.read_csv(ROOT / "csvs" / "clips.csv", index_col=0)
info = clips_csv.groupby("subject", sort=False).agg(**{
    "sarcopenia-normal": ("sarcopenia-normal", "first"),
    "original_subject_idx": ("original_subject_idx", "first"),
    "clip_count": ("clip_path", "size"),
    "stable": ("stable-unstable", lambda s: int((s == "stable").sum())),
    "unstable": ("stable-unstable", lambda s: int((s == "unstable").sum())),
}).reset_index()
# keep the subject order of the original partition csv (sarcopenia 1001.. first, then normal)
orig = pd.read_csv(ROOT / "20251210_0105" / "partition1.csv", index_col=0)
info = info.set_index("subject").loc[orig["subject"]].reset_index()
rows_of = tab.groupby("subject").indices  # subject -> row positions in X (clip order preserved)


def make_folds(rng):
    """fold id per subject: within each group, sort by instability rate (random tie-break), deal out in random permutations of K."""
    fold = pd.Series(-1, index=subj.index)
    for g, d in subj.groupby("group"):
        o = d.assign(j=rng.random(len(d))).sort_values(["unst", "j"]).index.to_numpy()
        ids = []
        for i in range(0, len(o), args.k):
            ids.extend(rng.permutation(args.k)[: len(o[i:i + args.k])])
        fold[o] = ids
    return fold.to_numpy()


def pick_val(rest, rng, n_val):
    """n_val validation subjects from `rest`, proportional by group."""
    take = []
    for g, d in rest.groupby("group"):
        n = int(round(n_val * len(d) / len(rest)))
        take.extend(rng.choice(d.subject.to_numpy(), size=min(n, len(d)), replace=False))
    return set(take)


rows = []
for r in range(args.repeats):
    rng = np.random.default_rng(args.seed + r)
    fold = make_folds(rng)
    outdir = ROOT / args.out / f"{args.prefix}{r:02d}"
    outdir.mkdir(parents=True, exist_ok=True)
    for k in range(args.k):
        test = set(subj.subject[fold == k])
        rest = subj[fold != k]
        val = pick_val(rest, rng, args.val_subjects)
        split = {s: ("test" if s in test else "val" if s in val else "train") for s in subj.subject}
        pcsv = info.assign(partition=k + 1, split=info.subject.map(split))
        pcsv.to_csv(outdir / f"partition{k + 1}.csv")
        (outdir / f"partition{k + 1}.txt").write_text(f"Partition {k + 1}\n")  # train.py copies this file too
        arrs = {}
        for s in ("train", "val", "test"):
            # same rule as partition_assign_skeletons.py: csv subject order, then the clips of that subject
            idx = np.concatenate([rows_of[u] for u in pcsv.subject[pcsv.split == s]])
            arrs[f"x_{s}"], arrs[f"len_{s}"], arrs[f"y_{s}"] = X[idx], L[idx], Y[idx]
        np.savez(outdir / f"partition{k + 1}.npz", **arrs)
        grp = pcsv["sarcopenia-normal"]
        for _, q in pcsv.iterrows():
            rows.append(dict(repeat=r, fold=k + 1, subject=q.subject, split=q.split, group=q["sarcopenia-normal"]))
        n = {s: int((pcsv.split == s).sum()) for s in ("train", "val", "test")}
        sa = int(((pcsv.split == "test") & (grp == "sarcopenia")).sum())
        print(f"repeat {r:02d} fold {k + 1}: subjects {n}; test sarcopenia {sa}; "
              f"clips train/val/test {len(arrs['y_train'])}/{len(arrs['y_val'])}/{len(arrs['y_test'])}")

a = pd.DataFrame(rows)
a.to_csv(ROOT / "cv5_assignments.csv", index=False)
t = a[a.split == "test"].groupby(["repeat", "subject"]).size()
print(f"\nevery subject tested exactly once per repeat: {bool((t == 1).all())}  ({t.index.get_level_values(1).nunique()} subjects)")
print(f"wrote {ROOT / 'cv5_assignments.csv'}")
