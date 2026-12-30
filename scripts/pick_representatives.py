"""Pre-specified rule for the trajectory figure (no cherry-picking): in each group take the two subjects whose
repeat-averaged instability rate is closest to the group MEDIAN, and print their video keys.
  python pick_representatives.py --scores results/cv5_sliding_subject_scores.csv --score R_all"""
import argparse, numpy as np, pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True); ap.add_argument('--score',default='R_all')
ap.add_argument('--root',default='data'); a=ap.parse_args()
d=pd.read_csv(a.scores); A=d.groupby('subject').agg(group=('group','first'),s=(a.score,'mean')).reset_index()
tab=pd.read_csv(f'{a.root}/npz_row_to_clip.csv'); keys={str(k):v for k,v in tab.groupby('subject').key.unique().items()}
for g in ['normal','sarcopenia']:
    x=A[A.group==g]; med=x.s.median(); x=x.assign(dist=(x.s-med).abs()).sort_values('dist').head(2)
    print(f'{g}: group median {med:.3f} (IQR {x.s.quantile(.25) if False else A[A.group==g].s.quantile(.25):.3f}-{A[A.group==g].s.quantile(.75):.3f})')
    for _,r in x.iterrows(): print(f'   subject {r.subject}: mean {a.score} {r.s:.3f}; video keys {list(keys[str(r.subject)])}')
