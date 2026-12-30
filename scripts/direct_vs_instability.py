"""Paired comparison: direct subject-level prediction of sarcopenia from skeleton features (LR, 225 features)
versus the instability rate of the clip classifier, on the same subjects, repeats and folds.
Run from the repository root (paths are relative):
  python direct_vs_instability.py --root data --preds results/preds_e1_full.csv --scores results/cv5_sliding_subject_scores.csv --score R_all
Outputs cv5_direct_scores.csv and prints both AUCs and the paired bootstrap difference."""
import argparse, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser(); ap.add_argument('--root',default='data'); ap.add_argument('--preds',required=True)
ap.add_argument('--scores',required=True); ap.add_argument('--score',default='R_all')
ap.add_argument('--repeats',type=int,default=10); ap.add_argument('--boot',type=int,default=2000); ap.add_argument('--seed',type=int,default=0); a=ap.parse_args()
P=pd.read_csv(a.preds)
def feats(f):
    d=np.abs(np.diff(f,axis=0)).mean(0)
    return np.concatenate([f.std(0).ravel(),(np.percentile(f,95,0)-np.percentile(f,5,0)).ravel(),d.ravel()])
rows=[];F=[]
for fold in range(1,6):
    z=np.load(f'{a.root}/skateformer/data/sarcopenia/cv5_rep00/partition{fold}.npz',allow_pickle=True)
    pr=P[(P.repeat==0)&(P.fold==fold)].reset_index(drop=True)
    X,Ln,Y=z['x_test'],z['len_test'],z['y_test']; assert len(X)==len(pr)
    assert (Y.argmax(1)==pr.y.values).all(),'label order mismatch'
    for i in range(len(X)):
        T=int(Ln[i]); F.append(feats(X[i,:T].reshape(T,2,25,3)[:,0])); rows.append(pr.iloc[i][['subject','group']])
C=pd.DataFrame(rows).reset_index(drop=True); F=np.array(F); C['sarc']=(C.group=='sarcopenia').astype(int)
S=C.groupby('subject').agg(sarc=('sarc','first')).reset_index()
SF=pd.DataFrame(F).groupby(C.subject.values).mean().loc[S.subject.values].values; sid={s:i for i,s in enumerate(S.subject)}
def model(): return make_pipeline(StandardScaler(),LogisticRegression(C=0.1,class_weight='balanced',max_iter=2000))
direct=np.full((a.repeats,len(S)),np.nan)
for r in range(a.repeats):
    for f in range(1,6):
        te=np.array([sid[s] for s in P[(P.repeat==r)&(P.fold==f)].subject.unique()]); tr=np.setdiff1d(np.arange(len(S)),te)
        direct[r,te]=model().fit(SF[tr],S.sarc.values[tr]).predict_proba(SF[te])[:,1]
assert not np.isnan(direct).any()
D=pd.read_csv(a.scores); assert set(D.subject)==set(S.subject),'subject ids differ between files'
inst=np.full_like(direct,np.nan)
for r in range(a.repeats):
    g=D[D['repeat']==r].set_index('subject')[a.score]; inst[r]=g.loc[S.subject.values].values
assert not np.isnan(inst).any()
y=S.sarc.values
pd.DataFrame({'subject':np.tile(S.subject.values,a.repeats),'repeat':np.repeat(np.arange(a.repeats),len(S)),
    'direct':direct.ravel(),'instability':inst.ravel(),'sarc':np.tile(y,a.repeats)}).to_csv('cv5_direct_scores.csv',index=False)
def auc(sc,idx): return np.mean([roc_auc_score(y[idx],sc[r,idx]) for r in range(a.repeats)])
rng=np.random.default_rng(a.seed); all_=np.arange(len(S)); i0=np.where(y==0)[0]; i1=np.where(y==1)[0]; bd=[];bi=[];bf=[]
for _ in range(a.boot):
    b=np.r_[rng.choice(i0,len(i0)),rng.choice(i1,len(i1))]; ad,ai=auc(direct,b),auc(inst,b); bd.append(ad); bi.append(ai); bf.append(ai-ad)
ci=lambda v:(np.percentile(v,2.5),np.percentile(v,97.5))
print(f'direct prediction AUC   {auc(direct,all_):.3f} (95% CI {ci(bd)[0]:.3f}-{ci(bd)[1]:.3f})')
print(f'instability ({a.score}) AUC {auc(inst,all_):.3f} (95% CI {ci(bi)[0]:.3f}-{ci(bi)[1]:.3f})')
print(f'paired difference (instability - direct) {auc(inst,all_)-auc(direct,all_):+.3f} (95% CI {ci(bf)[0]:+.3f} to {ci(bf)[1]:+.3f}); n={len(S)} ({int(y.sum())} sarcopenia)')
