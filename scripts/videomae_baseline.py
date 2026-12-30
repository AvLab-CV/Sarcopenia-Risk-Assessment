"""R1-4: raw-video baseline. Fine-tunes a pretrained VideoMAE video classifier on the 3-second clips,
using exactly the same subject-level five-fold partitions as the skeleton model.

Setup (once):  pip install transformers accelerate opencv-python
Dry run (checks the folds, trains nothing):
  python scripts/videomae_baseline.py --dry-run
Run (repetitions 0-2, about 15 minutes per repetition on one GPU):
  python scripts/videomae_baseline.py --repeats 0,1,2
Outputs (--out): preds_videomae.csv (clip-level probabilities) and a printed summary.
The model is trained for a fixed number of epochs and evaluated at the last epoch; the test fold is never used
for model selection. Hyper-parameters are defaults and were not tuned.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="csvs/clips.csv")
ap.add_argument("--video-dir", default="all_124_nosub1_resized700x700")
ap.add_argument("--assign", default="cv5_assignments.csv")
ap.add_argument("--out", default="videomae_baseline")
ap.add_argument("--repeats", default="0,1,2")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--model", default="MCG-NJU/videomae-base-finetuned-kinetics")
ap.add_argument("--frames", type=int, default=16)
ap.add_argument("--size", type=int, default=224)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

clips = pd.read_csv(a.clips, index_col=0)
clips["y"] = (clips["stable-unstable"] == "unstable").astype(int)
print("clips:", len(clips), "unstable:", int(clips.y.sum()), "subjects:", clips.subject.nunique())

def fold_map(assign, r):
    """Return {subject: fold} for repetition r from either a long or a wide assignment table."""
    cols = list(assign.columns)
    lc = {c.lower(): c for c in cols}
    sub = next((lc[k] for k in ("subject", "subject_id", "subj") if k in lc), None)
    if sub is None:
        raise SystemExit(f"no subject column in {cols}")
    rep = next((c for c in cols if c.lower() in ("repeat", "rep", "repetition", "r")), None)
    fold = next((c for c in cols if c.lower() in ("fold", "test_fold", "f")), None)
    spl = lc.get("split")
    if rep is not None and fold is not None and spl is not None:
        d = assign[(assign[rep] == r) & (assign[spl] == "test")]   # the fold in which the subject is tested
        assert d[sub].is_unique, "a subject is tested in more than one fold"
        return dict(zip(d[sub], d[fold]))
    if rep is not None and fold is not None:
        d = assign[assign[rep] == r]
        return dict(zip(d[sub], d[fold]))
    wide = {int(re.findall(r"\d+", c)[-1]): c for c in cols if c != sub and re.search(r"\d", c)}
    if r in wide:
        return dict(zip(assign[sub], assign[wide[r]]))
    raise SystemExit(f"cannot read repetition {r} from columns {cols}")

assign = pd.read_csv(a.assign)
print("assignment columns:", list(assign.columns), "rows:", len(assign))
repeats = [int(x) for x in a.repeats.split(",")]
plan = {}
for r in repeats:
    fm = fold_map(assign, r)
    f = clips.subject.map(fm)
    if f.isna().any():
        raise SystemExit(f"repetition {r}: {int(f.isna().sum())} clips have no fold (check subject ids)")
    plan[r] = f.astype(int).values
    ks = sorted(set(plan[r]))
    print(f"repeat {r}: folds {ks}, test clips per fold {[int((plan[r] == k).sum()) for k in ks]}")
    # all clips of a subject must share a fold
    assert (clips.assign(f=plan[r]).groupby("subject").f.nunique() == 1).all(), "subject split across folds"
if a.dry_run:
    print("dry run only; nothing trained")
    raise SystemExit

import cv2
import torch
from sklearn.metrics import roc_auc_score
from transformers import VideoMAEForVideoClassification

cache = out / "cache"
cache.mkdir(exist_ok=True)

# File names end in a stability suffix (_0 / _1) that can be out of date for a few clips; the label always
# comes from clips.csv, so a clip is found by its name without that suffix.
import os
by_stem = {f.rsplit("_", 1)[0]: f for f in os.listdir(a.video_dir) if f.endswith(".mp4")}
def load_clip(name):
    p = cache / (name + ".npy")
    if p.exists():
        return np.load(p)
    fname = by_stem[name.rsplit("_", 1)[0]]
    cap = cv2.VideoCapture(str(Path(a.video_dir) / fname))
    fr = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(cv2.resize(im, (a.size, a.size)), cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(fr) >= a.frames, f"{name}: only {len(fr)} frames"
    idx = np.linspace(0, len(fr) - 1, a.frames).round().astype(int)
    x = np.stack([fr[i] for i in idx])
    np.save(p, x)
    return x

print("loading clips ...")
X = np.stack([load_clip(n) for n in clips.clip_path])  # N, T, H, W, 3 uint8
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
def prep(xb):
    t = torch.from_numpy(xb).permute(0, 1, 4, 2, 3).float() / 255.0
    return ((t - mean) / std)

dev = "cuda"
y_all = clips.y.values
rows = []
for r in repeats:
    f_of = plan[r]
    for k in sorted(set(f_of)):
        torch.manual_seed(1000 * r + int(k)); np.random.seed(1000 * r + int(k))
        tr = np.where(f_of != k)[0]; te = np.where(f_of == k)[0]
        model = VideoMAEForVideoClassification.from_pretrained(a.model, num_labels=2, ignore_mismatched_sizes=True).to(dev)
        w = torch.tensor([1.0, (y_all[tr] == 0).sum() / max((y_all[tr] == 1).sum(), 1)], device=dev, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        steps = a.epochs * int(np.ceil(len(tr) / a.bs))
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
        for ep in range(a.epochs):
            model.train(); perm = np.random.permutation(tr); tot = 0
            for i in range(0, len(perm), a.bs):
                b = perm[i:i + a.bs]
                xb = prep(X[b]).to(dev)
                if np.random.rand() < 0.5:
                    xb = torch.flip(xb, dims=[4])
                yb = torch.from_numpy(y_all[b]).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = model(pixel_values=xb).logits
                loss = torch.nn.functional.cross_entropy(lo.float(), yb, weight=w)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item() * len(b)
            print(f"rep {r} fold {k} epoch {ep + 1}/{a.epochs} loss {tot / len(tr):.4f}", flush=True)
        model.eval(); pr = []
        with torch.no_grad():
            for i in range(0, len(te), a.bs):
                xb = prep(X[te[i:i + a.bs]]).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pr.append(torch.softmax(model(pixel_values=xb).logits.float(), 1)[:, 1].cpu().numpy())
        pr = np.concatenate(pr)
        for c, p in zip(clips.clip_path.values[te], pr):
            rows.append(dict(clip_path=c, repeat=r, fold=int(k), prob_unstable=float(p), y=int(clips.set_index("clip_path").y[c])))
        pd.DataFrame(rows).to_csv(out / "preds_videomae.csv", index=False)
        del model, opt; torch.cuda.empty_cache()

P = pd.DataFrame(rows)
res = []
for r, g in P.groupby("repeat"):
    res.append(dict(repeat=r, acc=((g.prob_unstable > 0.5).astype(int) == g.y).mean(), auc=roc_auc_score(g.y, g.prob_unstable), n=len(g)))
R = pd.DataFrame(res); print(R.round(3).to_string(index=False))
print(f"accuracy {R.acc.mean():.3f} +/- {R.acc.std(ddof=1):.3f}   ROC-AUC {R.auc.mean():.3f} +/- {R.auc.std(ddof=1):.3f}   (repeats: {len(R)})")
