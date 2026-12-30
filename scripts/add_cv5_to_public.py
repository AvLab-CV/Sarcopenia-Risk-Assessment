"""Add the five-fold cross-validation splits to the public package.

Matches every clip of every cv5 partition to its public clip_id by the content of its skeleton array,
so no private identifier is needed, and writes cv5_splits.csv: clip_id plus one column per
repetition and fold (r00_f1 ... r09_f5) with the value train, val or test.

Usage (run where the private cv5 partitions are):
  python scripts/add_cv5_to_public.py --pkg public_package --cv5 skateformer/data/sarcopenia
"""
import argparse
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", default="public_package")
ap.add_argument("--cv5", default="skateformer/data/sarcopenia")
ap.add_argument("--prefix", default="cv5_rep")
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--folds", type=int, default=5)
a = ap.parse_args()

def h(x):
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()

z = np.load(Path(a.pkg) / "skeletons.npz", allow_pickle=False)
lab = pd.read_csv(Path(a.pkg) / "labels.csv")
by_hash = {h(z[c]): c for c in lab.clip_id}
assert len(by_hash) == len(lab) == 370, "skeleton arrays in the package are not unique"

cols = {}
for r in range(a.repeats):
    for f in range(1, a.folds + 1):
        d = np.load(Path(a.cv5) / f"{a.prefix}{r:02d}" / f"partition{f}.npz", allow_pickle=True)
        col = {}
        for s in ("train", "val", "test"):
            for i in range(len(d[f"len_{s}"])):
                n = int(d[f"len_{s}"][i])
                c = by_hash.get(h(d[f"x_{s}"][i][:n]))
                assert c is not None, f"clip not found in the public package (rep {r}, fold {f}, {s}, row {i})"
                assert c not in col, "clip appears twice in one partition"
                col[c] = s
        assert len(col) == 370, f"rep {r} fold {f}: {len(col)} clips"
        cols[f"r{r:02d}_f{f}"] = col
    tested = sum((np.array([cols[f"r{r:02d}_f{f}"][c] == "test" for c in lab.clip_id]) for f in range(1, a.folds + 1)))
    assert (tested == 1).all(), f"rep {r}: not every clip is tested exactly once"
    print("repeat", r, "ok")

df = pd.DataFrame({"clip_id": lab.clip_id})
for k, col in cols.items():
    df[k] = [col[c] for c in lab.clip_id]
df.to_csv(Path(a.pkg) / "cv5_splits.csv", index=False)
print("wrote", Path(a.pkg) / "cv5_splits.csv", df.shape)
