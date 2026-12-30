#!/usr/bin/env python3
"""R3-8: subject-level score with a 32-frame stride (50 % overlap), taken as every 4th window of the stride-8 predictions.
Same reading logic as aggregate_sliding.py. No new inference needed. Run from the repository root (paths are relative):
  python aggregate_stride32.py
Writes cv5_stride32_summary.csv."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ap=argparse.ArgumentParser()
ap.add_argument("--root",default="data"); ap.add_argument("--skate",default="skateformer")
ap.add_argument("--prefix",default="cv5_rep"); ap.add_argument("--infer-data",default="data/tg_skels_124_full_inference.npz")
ap.add_argument("--boot",type=int,default=2000); ap.add_argument("--keys-from-csv",default=None)
a=ap.parse_args(); ROOT=Path(a.root); SK=ROOT/a.skate
tab=pd.read_csv(ROOT/"npz_row_to_clip.csv"); key2subj=tab.groupby("key").subject.first().to_dict()
subj_group={s:("sarcopenia" if k.startswith("1_") else "normal") for k,s in key2subj.items()}
keys=sorted(np.load(a.infer_data,allow_pickle=True).files); assign=pd.read_csv(ROOT/"cv5_assignments.csv")
parse=lambda s: np.fromstring(str(s).replace("["," ").replace("]"," ").replace("\n"," "),sep=" ")
STR={"stride8 (every window)":1,"stride32 (50% overlap)":4,"stride64 (non-overlapping)":8}
recs=[]
for rdir in sorted((SK/"work_dir").glob(f"{a.prefix}[0-9]*")):
    rep=int(rdir.name[len(a.prefix):])
    for sdir in sorted(rdir.glob("partition[0-9]_sliding")):
        f=sdir/"sliding_window_windowsize64_stride8.csv"
        if not f.exists(): continue
        k=int(sdir.name.replace("partition","").replace("_sliding",""))
        test_subj=set(assign[(assign["repeat"]==rep)&(assign.fold==k)&(assign.split=="test")].subject)
        for _,r in pd.read_csv(f).iterrows():
            key=keys[int(r["index"])] if pd.isna(r.get("clip")) or r.get("clip") is None else str(r["clip"])
            if key not in key2subj or key2subj[key] not in test_subj: continue
            p=parse(r["predictions"])
            if len(p)==0: continue
            d=dict(repeat=rep,subject=key2subj[key],n8=len(p))
            for n,s in STR.items(): d[n]=float((p[::s]>0.5).mean()); d["nwin_"+n]=len(p[::s])
            recs.append(d)
S=pd.DataFrame(recs); S["group"]=S.subject.map(subj_group); N=len(set(key2subj.values()))
chk=S.groupby("repeat").subject.nunique(); full=S[S["repeat"].isin(chk[chk==N].index)]
print("complete repeats:",sorted(int(x) for x in chk[chk==N].index))
y=lambda d:(d.group=="sarcopenia").astype(int).to_numpy()
rows=[]
for n in STR:
    per=[roc_auc_score(y(g),g[n]) for _,g in full.groupby("repeat")]
    A=full.groupby("subject").agg(group=("group","first"),s=(n,"mean")).reset_index()
    rng=np.random.default_rng(0); idx={g:np.where(A.group==g)[0] for g in ("sarcopenia","normal")}; b=[]
    for _ in range(a.boot):
        i=np.concatenate([rng.choice(idx[g],len(idx[g])) for g in idx]); b.append(roc_auc_score(y(A.iloc[i]),A.s.iloc[i]))
    rows.append(dict(score=n,windows_per_clip=full["nwin_"+n].mean(),auc_mean_per_repeat=np.mean(per),auc_sd=np.std(per,ddof=1),
                     auc_repeat_avg=roc_auc_score(y(A),A.s),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
T=pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.to_csv("cv5_stride32_summary.csv",index=False)
