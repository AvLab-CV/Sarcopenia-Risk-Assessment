"""ROC + distribution figure for the subject-level instability rate (replaces risk_dist.pdf).
Run from the repository root (paths are relative):
  python make_risk_figure.py --scores results/cv5_sliding_subject_scores.csv --score R_all
Prints the numbers it plots; no value is typed in by hand."""
import argparse, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True); ap.add_argument('--score',default='R_all')
ap.add_argument('--out',default='risk_dist'); a=ap.parse_args()
d=pd.read_csv(a.scores); d['y']=(d.group=='sarcopenia').astype(int)
per=[roc_auc_score(g.y,g[a.score]) for _,g in d.groupby('repeat')]
A=d.groupby('subject').agg(y=('y','first'),s=(a.score,'mean')).reset_index()
auc_avg=roc_auc_score(A.y,A.s)
print(f'score {a.score}: mean per-repeat AUC {np.mean(per):.3f} (SD {np.std(per,ddof=1):.3f}), repeat-averaged AUC {auc_avg:.3f}, '
      f'subjects {len(A)} (sarcopenia {int(A.y.sum())}), repeats {len(per)}')
import matplotlib.font_manager as fm
_avail={f.name for f in fm.fontManager.ttflist}
_font=next((n for n in ['Times New Roman','Liberation Serif','Nimbus Roman','TeX Gyre Termes','FreeSerif','STIXGeneral','DejaVu Serif'] if n in _avail),'DejaVu Serif')
print('font used:',_font)
plt.rcParams.update({'font.family':'serif','font.serif':[_font],'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'font.size':7,'axes.linewidth':.6})
fig,ax=plt.subplots(1,2,figsize=(3.5,1.9),gridspec_kw={'width_ratios':[1,1.1]})
for _,g in d.groupby('repeat'):
    f,t,_=roc_curve(g.y,g[a.score]); ax[0].plot(f,t,color='0.8',lw=.5)
f,t,_=roc_curve(A.y,A.s); ax[0].plot(f,t,color='tab:blue',lw=1.3,label='repeat-averaged')
ax[0].plot([0,1],[0,1],'k--',lw=.5); ax[0].set_xlabel('1 - Specificity'); ax[0].set_ylabel('Sensitivity')
ax[0].set_title(f'ROC (AUC {np.mean(per):.3f})',fontsize=7)
rng=np.random.default_rng(0)
for i,(lab,v) in enumerate([('Normal',A[A.y==0].s),('Sarcopenia',A[A.y==1].s)]):
    ax[1].boxplot(v,positions=[i],widths=.5,showfliers=False,medianprops=dict(color='k',lw=.8))
    ax[1].scatter(i+rng.uniform(-.17,.17,len(v)),v,s=4,alpha=.6,color=['tab:blue','tab:red'][i],linewidths=0)
ax[1].axhline(.5,color='k',ls='--',lw=.5); ax[1].set_xticks([0,1]); ax[1].set_xticklabels(['Normal','Sarcopenia'])
ax[1].set_ylabel('Instability rate $R$'); ax[1].set_title('Distribution',fontsize=7)
plt.tight_layout(pad=.4); fig.savefig(a.out+'.pdf'); fig.savefig(a.out+'.png',dpi=300); print('wrote',a.out+'.pdf/.png')
