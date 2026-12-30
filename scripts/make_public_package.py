"""Build the public skeleton package from the local (private) files.

Output (--out): skeletons.npz (one array (T, 150) per clip, keys clip_0001 ...) and labels.csv
(clip_id, stability, split_p1, split_p2, split_p3). Subject ids, diagnosis, sex, clip paths and
time stamps are never written. Clip ids are random and the rows are shuffled.
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--data", default="skateformer/data/sarcopenia/20251209_1738")
ap.add_argument("--out", default="public_package")
ap.add_argument("--seed", type=int, default=None)
a = ap.parse_args()
R = Path(a.root)

tab = pd.read_csv(R / "npz_row_to_clip.csv")
parts = sorted(tab.partition.unique())
assert len(parts) == 3, parts
skel, label, split, subj = {}, {}, {}, {}
n_diff = 0
for k in parts:
    z = np.load(R / a.data / f"partition{k}.npz", allow_pickle=True)
    for _, r in tab[tab.partition == k].iterrows():
        s = r["split"]
        i = int(r["row"])
        n = int(z[f"len_{s}"][i])
        x = np.asarray(z[f"x_{s}"][i][:n], dtype=np.float32)
        y = int(np.argmax(z[f"y_{s}"][i]))
        c = r["clip_path"]
        if c in skel:
            n_diff += int(x.shape != skel[c].shape or not np.allclose(x, skel[c]))
            assert label[c] == y, "label differs between partitions"
        else:
            skel[c], label[c] = x, y
        split.setdefault(c, {})[k] = s
        subj[(k, r["subject"])] = subj.get((k, r["subject"]), set()) | {s}
assert len(skel) == 370, f"expected 370 clips, found {len(skel)}"
assert all(len(v) == 1 for v in subj.values()), "a subject is split across train/val/test within a partition"
lab_tab = pd.to_numeric(tab["label"], errors="coerce")
if lab_tab.notna().all():
    chk = tab.drop_duplicates("clip_path").set_index("clip_path")["label"].astype(int)
    assert all(int(chk[c]) == label[c] for c in label), "label column disagrees with y arrays"
print("clips with different arrays across partitions:", n_diff, "(first partition's copy is released)")

rng = np.random.default_rng(a.seed)
clips = sorted(skel)
rng.shuffle(clips)
ids = {c: f"clip_{i + 1:04d}" for i, c in enumerate(clips)}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "skeletons.npz", **{ids[c]: skel[c] for c in clips})
df = pd.DataFrame({"clip_id": [ids[c] for c in clips], "stability": [label[c] for c in clips]})
for j, k in enumerate(parts, 1):
    df[f"split_p{j}"] = [split[c][k] for c in clips]
df.to_csv(out / "labels.csv", index=False)

txt = (out / "labels.csv").read_text().lower()
for w in ("sarcopenia", "normal", "subject", "sex", "male", ".mp4"):
    assert w not in txt, f"forbidden token in labels.csv: {w}"
print("wrote", out, "| clips:", len(clips), "| unstable:", int(df.stability.sum()))
print(df.head(3).to_string(index=False))
