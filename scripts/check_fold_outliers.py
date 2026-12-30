"""Is some (repeat, fold) model systematically more 'unstable' than the rest?
  python check_fold_outliers.py --scores results/cv5_sliding_subject_scores.csv --preds results/preds_e1_full.csv
Prints (repeat x fold) tables of: mean subject R_all, and clip-level accuracy / mean P(unstable) on the test clips."""
import argparse, pandas as pd, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--scores',required=True); ap.add_argument('--preds',required=True); ap.add_argument('--score',default='R_all'); a=ap.parse_args()
S=pd.read_csv(a.scores); P=pd.read_csv(a.preds)
pd.set_option('display.width',200)
# fold of each subject per repeat comes from the preds file (the scores file has no fold id in some versions)
fold=P.groupby(['repeat','subject']).fold.first().reset_index()
S=S.drop(columns=[c for c in ['fold'] if c in S.columns]).merge(fold,on=['repeat','subject'])
t1=S.pivot_table(index='repeat',columns='fold',values=a.score,aggfunc='mean').round(3); print(f'mean subject {a.score} per repeat x fold:\n',t1,'\n')
P['acc']=((P.p>.5).astype(int)==P.y).astype(float); P['pu']=P.p
t2=P.pivot_table(index='repeat',columns='fold',values='acc',aggfunc='mean').round(3); print('clip accuracy per repeat x fold:\n',t2,'\n')
t3=P.pivot_table(index='repeat',columns='fold',values='pu',aggfunc='mean').round(3); print('mean clip P(unstable) per repeat x fold:\n',t3,'\n')
z=(t1-t1.values.mean())/t1.values.std(); o=[(r,f,round(float(z.loc[r,f]),2)) for r in z.index for f in z.columns if abs(z.loc[r,f])>2.5]
print('cells more than 2.5 SD from the overall mean of mean-R:',o if o else 'none')
