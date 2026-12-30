"""R3-10 / R1-5 / R2-3: cutoffs, Youden, calibration, decision curve, missed-subject analysis.
No training needed. Run from the repository root (paths are relative):
  python threshold_calibration_dca.py --scores results/cv5_sliding_subject_scores.csv
Outputs: cv5_thresholds.csv, cv5_dca.csv, cv5_missed_subjects.csv, cv5_calibration_dca.pdf (+ printed numbers)
"""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True)
ap.add_argument('--score',default='R_all'); ap.add_argument('--boot',type=int,default=2000); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args(); rng=np.random.default_rng(a.seed)
d=pd.read_csv(a.scores); d['y']=(d.group=='sarcopenia').astype(int); s=a.score
print('rows',len(d),'repeats',d['repeat'].nunique(),'subjects',d.subject.nunique())
# ---- 1. cutoffs, pooled over repeats (each subject tested once per repeat); CI by subject-cluster bootstrap
subs=d.subject.unique(); by={k:g for k,g in d.groupby('subject')}
def metrics(t,c):
    f=t[s]>=c; y=t.y
    tp=(f&(y==1)).sum(); fn=((~f)&(y==1)).sum(); fp=(f&(y==0)).sum(); tn=((~f)&(y==0)).sum()
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return dict(sens=sens,spec=spec,ppv=tp/max(tp+fp,1),npv=tn/max(tn+fn,1),youden=sens+spec-1)
cuts=[0,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7]
rows=[]
for c in cuts:
    m=metrics(d,c) if c>0 else dict(sens=1,spec=0,ppv=d.y.mean(),npv=np.nan,youden=0)
    rows.append(dict(cutoff=c,**m))
T=pd.DataFrame(rows)
# bootstrap CI for each cutoff and for the Youden-optimal cutoff on a fine grid
grid=np.round(np.arange(0.01,0.96,0.01),2)
def best(t):
    j=[metrics(t,c)['youden'] for c in grid]; return grid[int(np.argmax(j))],max(j)
cstar,jstar=best(d); print('Youden-optimal cutoff on all data (exploratory, same data):',cstar,'J=',round(jstar,3),metrics(d,cstar))
bs={c:[] for c in cuts if c>0}; cb=[]
for _ in range(a.boot):
    pick=rng.choice(subs,len(subs)); t=pd.concat([by[k] for k in pick])
    for c in bs: bs[c].append([metrics(t,c)[k] for k in ('sens','spec')])
    cb.append(best(t)[0])
for c in bs:
    v=np.array(bs[c]); i=T.cutoff==c
    T.loc[i,['sens_lo','sens_hi']]=np.percentile(v[:,0],[2.5,97.5]); T.loc[i,['spec_lo','spec_hi']]=np.percentile(v[:,1],[2.5,97.5])
print(T.round(3).to_string(index=False)); T.to_csv('cv5_thresholds.csv',index=False)
print('bootstrap Youden cutoff: median',np.median(cb),'IQR',np.percentile(cb,[25,75]),'(unstable choice => report as exploratory)')
# ---- 2. calibration: logistic recalibration of R on sarcopenia (pooled), slope/intercept, binned
X=d[[s]].values; lr=LogisticRegression(C=1e6).fit(X,d.y); p=lr.predict_proba(X)[:,1]
print('calibration-in-the-large vs prevalence: mean predicted',round(p.mean(),3),'observed',round(d.y.mean(),3))
print('logistic slope of R:',round(lr.coef_[0][0],3),'intercept',round(lr.intercept_[0],3),
      '(note: this is a refit, not out-of-sample; R is a fraction, not a probability)')
d['bin']=pd.qcut(d[s].rank(method='first'),5,labels=False)
cal=d.groupby('bin').agg(meanR=(s,'mean'),obs=('y','mean'),n=('y','size')); print(cal.round(3))
# ---- 3. decision curve (net benefit) for rule R>=t, vs treat-all / treat-none; pooled over repeats
pt=np.arange(0.05,0.51,0.01); nb=[]
n=len(d)
for t in pt:
    f=d[s]>=cuts[8] if False else d[s]>=t   # rule: flag if R>=t used as the threshold probability proxy
    tp=(f&(d.y==1)).sum(); fp=(f&(d.y==0)).sum()
    nb.append(dict(thr=t,nb_model=tp/n-fp/n*t/(1-t),nb_all=d.y.mean()-(1-d.y.mean())*t/(1-t),nb_none=0))
D=pd.DataFrame(nb); D.to_csv('cv5_dca.csv',index=False)
print('decision curve: n thresholds where model NB > treat-all and > 0:',int(((D.nb_model>D.nb_all)&(D.nb_model>0)).sum()),'of',len(D))
print('NOTE: the R cut-off is used directly as the decision threshold here; state this in the text.')
# ---- 4. missed subjects (repeat-averaged), who is flagged and who is missed
g=d.groupby('subject').agg(y=('y','first'),R=(s,'mean'),R_min=(s,'min'),R_max=(s,'max'),
   flagged_frac=(s,lambda v:(v>=.5).mean())).reset_index()
for c in ['inst_rate','instability_rate','annot_inst_rate']:
    if c in d.columns: g[c]=d.groupby('subject')[c].first().values; break
g['missed']=(g.y==1)&(g.R<.5); g.sort_values(['y','R']).to_csv('cv5_missed_subjects.csv',index=False)
print('sarcopenia subjects',int(g.y.sum()),'with repeat-averaged R<0.5:',int(g.missed.sum()),
      '; with R<0.1 (almost never flagged):',int(((g.y==1)&(g.R<.1)).sum()))
# ---- figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif'],'pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(7.2,2.2))
ax[0].errorbar(T.cutoff[1:],T.sens[1:],fmt='o-',ms=3,label='Sensitivity'); ax[0].plot(T.cutoff[1:],T.spec[1:],'s-',ms=3,label='Specificity')
ax[0].set_xlabel('Cutoff on R'); ax[0].legend(fontsize=6)
ax[1].plot(cal.meanR,cal.obs,'o-'); ax[1].plot([0,.5],[d.y.mean()]*2,'k:',lw=.7); ax[1].set_xlabel('Mean R (quintile)'); ax[1].set_ylabel('Observed prevalence')
ax[2].plot(D.thr,D.nb_model,label='R rule'); ax[2].plot(D.thr,D.nb_all,'--',label='Treat all'); ax[2].axhline(0,c='k',lw=.7,label='Treat none')
ax[2].set_xlabel('Threshold probability'); ax[2].set_ylabel('Net benefit'); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig('cv5_calibration_dca.pdf'); print('saved cv5_calibration_dca.pdf')
