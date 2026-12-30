"""Stability-probability trajectories of chosen videos from the five-fold sliding-window predictions.
Uses repeat 0 and, for each video, the fold model that did NOT see that subject.
Run from the repository root (paths are relative) (pick two normal and two sarcopenia videos, e.g. keys such as 2_112 2_118 1_004 1_015):
  python make_trajectory_figure.py --keys 2_112 2_118 1_004 1_015 --repeat 0
Curves only (no skeleton overlay): edit the figure caption accordingly."""
import argparse, numpy as np, pandas as pd, matplotlib
from pathlib import Path
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(); ap.add_argument('--root',default='data')
ap.add_argument('--infer-data',default='data/tg_skels_124_full_inference.npz')
ap.add_argument('--prefix',default='cv5_rep'); ap.add_argument('--repeat',type=int,default=0)
ap.add_argument('--keys',nargs='+',required=True); ap.add_argument('--fps',type=float,default=30.0); a=ap.parse_args()
R=Path(a.root); tab=pd.read_csv(R/'npz_row_to_clip.csv'); key2subj=tab.groupby('key').subject.first().to_dict()
assign=pd.read_csv(R/'cv5_assignments.csv'); keys_npz=sorted(np.load(a.infer_data,allow_pickle=True).files)
def parse(s): return np.fromstring(str(s).replace('[',' ').replace(']',' ').replace('\n',' '),sep=' ')
def find_key(k):
    m=[x for x in key2subj if x==k or x.startswith(k)]
    assert len(m)==1,(k,m); return m[0]
import matplotlib.font_manager as fm
_avail={f.name for f in fm.fontManager.ttflist}
_font=next((n for n in ['Times New Roman','Liberation Serif','Nimbus Roman','TeX Gyre Termes','FreeSerif','STIXGeneral','DejaVu Serif'] if n in _avail),'DejaVu Serif')
print('font used:',_font)
plt.rcParams.update({'font.family':'serif','font.serif':[_font],'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'font.size':7,'axes.linewidth':.6})
fig,axes=plt.subplots(2,2,figsize=(3.5,2.6)); axes=axes.ravel()
for ax,k in zip(axes,a.keys):
    key=find_key(k); subj=key2subj[key]
    fold=int(assign[(assign['repeat']==a.repeat)&(assign.subject==subj)&(assign.split=='test')].fold.iloc[0])
    f=R/'skateformer'/'work_dir'/f'{a.prefix}{a.repeat:02d}'/f'partition{fold}_sliding'/'sliding_window_windowsize64_stride8.csv'
    df=pd.read_csv(f); p=None
    for _,r in df.iterrows():
        kk=str(r['clip']) if 'clip' in df.columns and not pd.isna(r.get('clip')) else keys_npz[int(r['index'])]
        if kk==key: p=parse(r['predictions']); break
    assert p is not None,('video not found in',f)
    t=(np.arange(len(p))*8+32)/a.fps; grp='Sarcopenia' if key.startswith('1_') else 'Normal'
    ax.plot(t,p,color='k',lw=.8); ax.axhline(.5,color='k',ls='--',lw=.4)
    ax.fill_between(t,0,1,where=p>.5,color='tab:red',alpha=.2,step=None); ax.fill_between(t,0,1,where=p<=.5,color='tab:blue',alpha=.2)
    ax.set_ylim(0,1); ax.set_xlim(t[0],t[-1]); ax.set_title(f'{key} ({grp}), R={np.mean(p>.5):.2f}',fontsize=6)
    ax.set_xlabel('Time (s)',fontsize=6); ax.set_ylabel('P(unstable)',fontsize=6)
    print(f'{key}: subject {subj}, fold {fold}, windows {len(p)}, R_all {np.mean(p>.5):.3f}')
plt.tight_layout(pad=.4); fig.savefig('stability_trajectories.pdf'); fig.savefig('stability_trajectories.png',dpi=300); print('wrote stability_trajectories.pdf/.png')
