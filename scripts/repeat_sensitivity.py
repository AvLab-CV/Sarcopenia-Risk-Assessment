"""Per-repeat subject-level numbers at R>=0.5 and AUC, with and without a chosen repeat.
  python repeat_sensitivity.py --scores results/cv5_sliding_subject_scores.csv --drop 0"""
import argparse, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True); ap.add_argument('--score',default='R_all'); ap.add_argument('--drop',type=int,default=0); a=ap.parse_args()
d=pd.read_csv(a.scores); d['y']=(d.group=='sarcopenia').astype(int); rows=[]
for r,g in d.groupby('repeat'):
    f=g[a.score]>=.5; rows.append(dict(repeat=r,auc=roc_auc_score(g.y,g[a.score]),flagged=f.mean(),sens=f[g.y==1].mean(),spec=(~f[g.y==0]).mean(),meanR_sarc=g[g.y==1][a.score].mean(),meanR_norm=g[g.y==0][a.score].mean()))
T=pd.DataFrame(rows).set_index('repeat'); print(T.round(3).to_string())
for lab,x in [('all repeats',T),(f'without repeat {a.drop}',T.drop(index=a.drop))]:
    print(f'{lab:22s} AUC {x.auc.mean():.3f}  flagged {x.flagged.mean():.3f}  sens {x.sens.mean():.3f}  spec {x.spec.mean():.3f}  mean R sarc/norm {x.meanR_sarc.mean():.3f}/{x.meanR_norm.mean():.3f}')
