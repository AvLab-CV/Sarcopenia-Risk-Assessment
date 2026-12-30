"""Rebuild the SkateFormer partition files from the public skeleton package.

Reads skeleton_data/skeletons.npz and skeleton_data/labels.csv and writes
<out>/partition1.npz ... partition3.npz with the keys used by train.py:
x_<split> (N, 1000, 150), len_<split> (N,), y_<split> (N, 2, one-hot; column 0 = stable, column 1 = unstable)
for split in train, val, test.

Usage (from the repository root):
  python scripts/make_partitions_from_public.py
  cd skateformer && python train.py --data_dt public --dt public
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="skeleton_data")
ap.add_argument("--out", default="skateformer/data/sarcopenia/public")
ap.add_argument("--max-frames", type=int, default=1000)
a = ap.parse_args()

z = np.load(Path(a.data) / "skeletons.npz", allow_pickle=False)
lab = pd.read_csv(Path(a.data) / "labels.csv")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

for p in (1, 2, 3):
    arrs = {}
    for s in ("train", "val", "test"):
        d = lab[lab[f"split_p{p}"] == s]
        x = np.zeros((len(d), a.max_frames, 150), dtype=np.float32)
        n = np.zeros(len(d), dtype=np.int64)
        for i, c in enumerate(d.clip_id):
            v = z[c]
            n[i] = len(v)
            x[i, : len(v)] = v
        arrs[f"x_{s}"], arrs[f"len_{s}"] = x, n
        arrs[f"y_{s}"] = np.eye(2, dtype=np.float32)[d.stability.to_numpy()]
    np.savez(out / f"partition{p}.npz", **arrs)
    print(f"partition{p}:", {s: len(arrs[f"len_{s}"]) for s in ("train", "val", "test")})
