"""Summarize subject/clip counts per split over all repeats x folds (no data is rewritten).
  python table_partitions.py --root data
Reads cv5_assignments.csv and npz_row_to_clip.csv."""
import argparse, pandas as pd, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--root',default='data'); a=ap.parse_args()
A=pd.read_csv(f'{a.root}/cv5_assignments.csv')
T=pd.read_csv(f'{a.root}/npz_row_to_clip.csv'); T=T[T.partition==1]
c=T.groupby('subject').agg(clips=('label','size'),unst=('label','sum')).reset_index()
A=A.merge(c,on='subject'); A['stab']=A.clips-A.unst
A['S']=(A.group=='sarcopenia').astype(int); A['N']=1-A.S
g=A.groupby(['repeat','fold','split']).agg(subjects=('subject','size'),S=('S','sum'),N=('N','sum'),clips=('clips','sum'),U=('unst','sum'),St=('stab','sum')).reset_index()
print('combinations (repeat x fold):',g.groupby(['repeat','fold']).ngroups)
for sp in ['train','val','test']:
    d=g[g.split==sp]
    f=lambda col:f"{d[col].mean():.1f} ({d[col].min()}-{d[col].max()})"
    print(f"{sp:5s} subjects {f('subjects')} | S {f('S')} N {f('N')} | clips {f('clips')} | unstable {f('U')} stable {f('St')}")
