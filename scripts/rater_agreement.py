"""Inter-rater agreement for the stable/unstable clip annotations.

Input : a local CSV (never commit it) with one row per 3-second clip and one
        column per rater, values 0 = stable, 1 = unstable, empty = not rated.
        Columns: clip, rater_01, rater_02, ...
Output: results/rater_agreement.txt (aggregated numbers only).

Usage : python scripts/rater_agreement.py --labels data/rater_labels.csv
"""
import argparse, os
import numpy as np, pandas as pd


def fleiss_kappa(counts):
    # counts: (n_clips, 2) number of raters choosing category 0/1 per clip
    n = counts.sum(1)
    assert (n == n[0]).all(), "Fleiss kappa needs the same number of ratings per clip"
    n = n[0]
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return (Pbar - Pe) / (1 - Pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/rater_labels.csv")
    ap.add_argument("--out", default="results/rater_agreement.txt")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    df = pd.read_csv(a.labels)
    R = df.drop(columns=["clip"]).to_numpy(float)
    assert not np.isnan(R).any(), "missing ratings: every rater must label every clip"
    n_clip, n_rat = R.shape
    counts = np.stack([(R == 0).sum(1), (R == 1).sum(1)], 1)
    kappa = fleiss_kappa(counts)
    rng = np.random.default_rng(0)
    bs = [fleiss_kappa(counts[rng.integers(0, n_clip, n_clip)]) for _ in range(a.boot)]
    unan = ((counts.max(1)) == n_rat).mean()
    maj = (R.mean(1) > 0.5).astype(int)
    agree = (R == maj[:, None]).mean(0)
    lines = [
        f"clips: {n_clip}, raters: {n_rat}",
        f"majority-vote unstable clips: {maj.sum()} ({maj.mean():.3f})",
        f"Fleiss kappa: {kappa:.3f} (95% CI {np.percentile(bs,2.5):.3f} to {np.percentile(bs,97.5):.3f}; clip bootstrap)",
        f"unanimous clips: {unan:.3f}",
        f"per-rater agreement with majority: min {agree.min():.3f}, median {np.median(agree):.3f}, max {agree.max():.3f}",
    ]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
