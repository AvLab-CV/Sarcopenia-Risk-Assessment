"""R3-4 / R1-5: positive and negative likelihood ratios of the instability rate R.
No training needed. Run from the repository root:
  python scripts/likelihood_ratios.py --scores results/cv5_sliding_subject_scores.csv
Pooled over the repetitions (each subject is tested once per repetition); 95% CIs by subject-cluster bootstrap.
LR+ = sensitivity / (1 - specificity); LR- = (1 - sensitivity) / specificity.
Output: cv5_likelihood_ratios.csv and the printed table.
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--score", default="R_all")
ap.add_argument("--cutoffs", default="0.2,0.3,0.5")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

d = pd.read_csv(a.scores)
d["y"] = (d.group == "sarcopenia").astype(int)
s = a.score
subs = d.subject.unique()
by = {k: g for k, g in d.groupby("subject")}

def lr(t, c):
    f = t[s] >= c
    y = t.y
    tp = (f & (y == 1)).sum(); fn = ((~f) & (y == 1)).sum()
    fp = (f & (y == 0)).sum(); tn = ((~f) & (y == 0)).sum()
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    with np.errstate(divide="ignore", invalid="ignore"):
        return sens, spec, sens / (1 - spec), (1 - sens) / spec

rows = []
for c in [float(x) for x in a.cutoffs.split(",")]:
    sens, spec, lrp, lrn = lr(d, c)
    bp, bn = [], []
    for _ in range(a.boot):
        pick = rng.choice(subs, len(subs))
        _, _, p, n = lr(pd.concat([by[k] for k in pick]), c)
        bp.append(p); bn.append(n)
    bp = np.array(bp); bn = np.array(bn)
    bp = bp[np.isfinite(bp)]; bn = bn[np.isfinite(bn)]
    rows.append(dict(cutoff=c, sens=sens, spec=spec, LR_pos=lrp, LR_pos_lo=np.percentile(bp, 2.5), LR_pos_hi=np.percentile(bp, 97.5),
                     LR_neg=lrn, LR_neg_lo=np.percentile(bn, 2.5), LR_neg_hi=np.percentile(bn, 97.5)))
T = pd.DataFrame(rows)
print(T.round(3).to_string(index=False))
T.to_csv("cv5_likelihood_ratios.csv", index=False)
