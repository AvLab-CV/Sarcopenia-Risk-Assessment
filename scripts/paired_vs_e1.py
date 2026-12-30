"""Paired comparison of a variant (2D, scratch-long) against the main model (E1, 3D) at clip level.
Subject-cluster bootstrap (2000), metrics averaged over repeats on the same clips.
  python paired_vs_e1.py --a results/preds_e1_full.csv --b results/preds_2d_full.csv --name 2D
Needs columns repeat, fold, clip_path, subject, y, p (as in skeleton_quality.py)."""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser(); ap.add_argument('--a',required=True); ap.add_argument('--b',required=True)
ap.add_argument('--name',default='variant'); ap.add_argument('--boot',type=int,default=2000); a=ap.parse_args()
A=pd.read_csv(a.a); B=pd.read_csv(a.b)
reps=sorted(set(A['repeat'])&set(B['repeat'])); print('repeats in common',reps,'(A has',A['repeat'].nunique(),', B has',B['repeat'].nunique(),')')
M=A[A['repeat'].isin(reps)].merge(B[B['repeat'].isin(reps)],on=['repeat','clip_path'],suffixes=('_a','_b'))
assert (M.y_a==M.y_b).all(); print('merged rows',len(M),'expected',len(reps)*370)
def stats(t):
    acc=[];auc=[]
    for r,g in t.groupby('repeat'):
        acc.append([((g.p_a>.5)==g.y_a).mean(),((g.p_b>.5)==g.y_a).mean()]); auc.append([roc_auc_score(g.y_a,g.p_a),roc_auc_score(g.y_a,g.p_b)])
    return np.mean(acc,0),np.mean(auc,0)
(a_acc,b_acc),(a_auc,b_auc)=stats(M)
print(f'E1 : acc {a_acc:.3f} AUC {a_auc:.3f}\n{a.name}: acc {b_acc:.3f} AUC {b_auc:.3f}')
rng=np.random.default_rng(0); subs=M.subject_a.unique(); by={k:g for k,g in M.groupby('subject_a')}; d=[]
for _ in range(a.boot):
    t=pd.concat([by[k] for k in rng.choice(subs,len(subs))]); (x,y),(u,v)=stats(t); d.append([y-x,v-u])
d=np.array(d)
for i,n in enumerate(['accuracy','ROC-AUC']):
    est=[b_acc-a_acc,b_auc-a_auc][i]; lo,hi=np.percentile(d[:,i],[2.5,97.5]); print(f'{a.name} minus E1 {n}: {est:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})')
