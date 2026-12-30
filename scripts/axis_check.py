"""Which skeleton axis is lateral vs walking direction? Prints facts only.
  python axis_check.py --npz data/tg_skels_124_full_inference.npz
NTU joints (0-based): 0 base spine, 1 mid spine, 4 L shoulder, 8 R shoulder, 12 L hip, 16 R hip, 20 spine-shoulder."""
import argparse, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--npz',required=True); a=ap.parse_args()
z=np.load(a.npz,allow_pickle=True); x=z['x_test']; L=z['len_test']; print('x_test',x.shape)
x=x.reshape(x.shape[0],x.shape[1],2,25,3)[:,:,0]            # body 0, (N,T,25,3)
sh=[];tr=[];hp=[]
for i in range(len(x)):
    f=x[i,:int(L[i])]; ok=np.abs(f).sum((1,2))>0; f=f[ok]
    if len(f)<30: continue
    sh.append(np.abs(f[:,4]-f[:,8]).mean(0))                 # shoulder-vector extent per axis
    hp.append(np.abs(f[:,12]-f[:,16]).mean(0))
    tr.append(np.abs(f[-1,0]-f[0,0]))                         # net displacement of spine base
for n,v in [('mean |shoulder vector| per axis (x,y,z): large = lateral axis',sh),('mean |hip vector| per axis',hp),('net displacement of spine base per axis: large = walking direction',tr)]:
    print(n, np.round(np.mean(v,0),3), ' median', np.round(np.median(v,0),3))
