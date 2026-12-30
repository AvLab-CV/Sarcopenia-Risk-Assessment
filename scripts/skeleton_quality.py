"""Skeleton quality of test clips vs. classifier errors (no keypoint confidence needed).
Pass --root with the data folder; the cv5_repNN directories are read from <root>/skateformer/data/sarcopenia. Uses cv5_repNN/partitionK.npz x_test and preds_e1_full.csv
(rows of one (repeat,fold) are in the same order as x_test; verified here by the label).
python skeleton_quality.py --root data --preds results/preds_e1_full.csv"""
import argparse, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser()
ap.add_argument('--root',default='data'); ap.add_argument('--preds',required=True)
ap.add_argument('--repeats',type=int,default=10); ap.add_argument('--out',default='cv5_skeleton_quality.csv')
a=ap.parse_args()
# NTU RGB+D 25-joint bones (1-based pairs -> 0-based)
B=[(1,2),(2,21),(3,21),(4,3),(5,21),(6,5),(7,6),(8,7),(9,21),(10,9),(11,10),(12,11),(13,1),(14,13),(15,14),(16,15),
   (17,1),(18,17),(19,18),(20,19),(22,23),(23,8),(24,25),(25,12)]
B=np.array([(i-1,j-1) for i,j in B])
def layouts(x,T):                       # x: (frames,150) -> candidate (T,25,3) arrays for body 0
    f=x[:T]
    return {'(M,V,C)':f.reshape(T,2,25,3)[:,0], '(C,V,M)':f.reshape(T,3,25,2)[:,:,:,0].transpose(0,2,1)}
def bone_cv(s):
    L=np.linalg.norm(s[:,B[:,0]]-s[:,B[:,1]],axis=2)          # (T,24)
    m=L.mean(0); ok=m>1e-6
    return np.median(L[:,ok].std(0)/m[ok]) if ok.any() else np.nan, L, m
def metrics(s):
    cv,L,m=bone_cv(s)
    scale=np.median(m[m>1e-6]) if (m>1e-6).any() else np.nan
    d=np.linalg.norm(np.diff(s,axis=0),axis=2)/scale            # per-joint step / typical bone length
    med=np.median(L,axis=0); dev=np.abs(L-med)/np.maximum(med,1e-6)
    return dict(bone_cv=cv, jitter_p95=np.percentile(d,95), jitter_max=d.max(),
                bad_frames=float((dev.max(1)>0.3).mean()))
P=pd.read_csv(a.preds); rows=[]; chosen=None
for r in range(a.repeats):
    for f in range(1,6):
        z=np.load(f'{a.root}/skateformer/data/sarcopenia/cv5_rep{r:02d}/partition{f}.npz',allow_pickle=True)
        X,Ln,Y=z['x_test'],z['len_test'],z['y_test']
        pr=P[(P.repeat==r)&(P.fold==f)].reset_index(drop=True)
        assert len(pr)==len(X),(r,f,len(pr),len(X))
        yl=(Y.argmax(1) if Y.ndim==2 else Y).astype(int)
        assert (yl==pr.y.values).all(),f'label order mismatch rep{r} fold{f}'
        if chosen is None:               # pick layout with the steadiest bone lengths
            sc={k:np.nanmedian([bone_cv(layouts(X[i],int(Ln[i]))[k])[0] for i in range(min(20,len(X)))]) for k in ['(M,V,C)','(C,V,M)']}
            chosen=min(sc,key=sc.get); print('layout scores (median bone CV, lower=right):',sc,'-> using',chosen)
        for i in range(len(X)):
            s=layouts(X[i],int(Ln[i]))[chosen]
            rows.append(dict(repeat=r,fold=f,clip_path=pr.clip_path[i],subject=pr.subject[i],y=pr.y[i],p=pr.p[i],**metrics(s)))
D=pd.DataFrame(rows); D['err']=((D.p>0.5).astype(int)!=D.y).astype(int)
C=D.groupby('clip_path').agg(y=('y','first'),err_rate=('err','mean'),bone_cv=('bone_cv','first'),jitter_p95=('jitter_p95','first'),
                              jitter_max=('jitter_max','first'),bad_frames=('bad_frames','first'),subject=('subject','first')).reset_index()
C.to_csv(a.out,index=False); print(f'\n{len(C)} clips -> {a.out}\n'); print(C[['bone_cv','jitter_p95','jitter_max','bad_frames']].describe().round(3).to_string())
wrong=C.err_rate>=0.5
print('\nclips misclassified in >=50% of repeats:',int(wrong.sum()),'of',len(C))
for m in ['bone_cv','jitter_p95','bad_frames']:
    u=mannwhitneyu(C[m][wrong],C[m][~wrong]); 
    print(f'{m:11s} misclassified median {C[m][wrong].median():.3f} vs correct {C[m][~wrong].median():.3f}  MWU p={u.pvalue:.3f}  AUC(err)={roc_auc_score(wrong,C[m]):.3f}')
    rho,p=spearmanr(C[m],C.y); print(f'{"":11s} vs annotated unstable: rho={rho:.3f} p={p:.3f}')
