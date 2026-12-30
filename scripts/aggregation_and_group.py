"""Compare subject-level scores and test the group difference.
Run from the repository root (paths are relative):
  python aggregation_and_group.py --scores results/cv5_sliding_subject_scores.csv
"""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True)
ap.add_argument('--boot',type=int,default=2000); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args(); rng=np.random.default_rng(a.seed)
d=pd.read_csv(a.scores)
d['y']=(d['group'].astype(str).str.lower().str.contains('sarc')|d['group'].isin([1,'1'])).astype(int)
cols=['R_nonoverlap','R_all','mean_p']
subj=d.groupby('subject').agg(y=('y','first'),**{c:(c,'mean') for c in cols}).reset_index()  # repeat-averaged
print('subjects',len(subj),'sarcopenia',int(subj.y.sum()),'(check: expect 124 / 31)')
def boot(f):
    v=[]
    s0=subj[subj.y==0].index.values; s1=subj[subj.y==1].index.values
    for _ in range(a.boot):
        i=np.r_[rng.choice(s0,len(s0)),rng.choice(s1,len(s1))]; v.append(f(subj.loc[i]))
    return np.percentile(v,[2.5,97.5])
rows=[]
for c in cols:
    auc=roc_auc_score(subj.y,subj[c]); lo,hi=boot(lambda t:roc_auc_score(t.y,t[c]))
    g1=subj.loc[subj.y==1,c]; g0=subj.loc[subj.y==0,c]
    dl,dh=boot(lambda t:t.loc[t.y==1,c].mean()-t.loc[t.y==0,c].mean())
    p=mannwhitneyu(g1,g0,alternative='two-sided').pvalue
    rows.append(dict(score=c,auc=auc,auc_lo=lo,auc_hi=hi,mean_sarc=g1.mean(),mean_norm=g0.mean(),
        diff=g1.mean()-g0.mean(),diff_lo=dl,diff_hi=dh,mwu_p=p))
r=pd.DataFrame(rows); print(r.round(3).to_string(index=False)); r.to_csv('cv5_aggregation_group.csv',index=False)
