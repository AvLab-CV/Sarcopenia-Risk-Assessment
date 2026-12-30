"""Write 2D copies of the cv5 partitions (depth coordinate set to 0). Does NOT touch the originals.
  python make_2d_partitions.py --src data/skateformer/data/sarcopenia --dst data/skateformer/data/sarcopenia_2d
Layout of the 150 values is (body 2, joint 25, coord 3), coord fastest (same as skeleton_quality.py checks).
The depth axis is chosen as the coordinate with the smallest mean extent (axis_check.py: z).
Each repeat is ~1.1 GB; check free disk first (df -h)."""
import argparse, os, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--src',required=True); ap.add_argument('--dst',required=True)
ap.add_argument('--repeats',type=int,default=10); a=ap.parse_args()
def ext(x,Ln):                                   # mean |coord - per-clip mean| per coordinate (body 0)
    e=[]
    for i in range(min(30,len(x))):
        s=x[i,:int(Ln[i])].reshape(-1,2,25,3)[:,0]; e.append(np.abs(s-s.mean((0,1))).mean((0,1)))
    return np.mean(e,0)
depth=None
for r in range(a.repeats):
    os.makedirs(f'{a.dst}/cv5_rep{r:02d}',exist_ok=True)
    for f in range(1,6):
        z=np.load(f'{a.src}/cv5_rep{r:02d}/partition{f}.npz',allow_pickle=True); d={k:z[k] for k in z.files}
        if depth is None:
            e=ext(d['x_train'],d['len_train']); depth=int(np.argmin(e)); print('mean extent per coordinate',e.round(3),'-> depth coordinate =',depth)
            assert depth==2, 'depth is not coordinate 2: stop and check the layout'
        for k in ('x_train','x_val','x_test'):
            x=d[k]; y=x.reshape(len(x),-1,2,25,3).copy(); y[...,depth]=0; d[k]=y.reshape(x.shape).astype(x.dtype)
        np.savez(f'{a.dst}/cv5_rep{r:02d}/partition{f}.npz',**d)
    print('rep',r,'done',flush=True)
