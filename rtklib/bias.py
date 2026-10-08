import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
from rtklib_eval import read_pos
pos=read_pos(sys.argv[1])
gt=pd.read_csv(sys.argv[2]+'/ground_truth.csv')
t=gt.UnixTimeMillis.values/1000; R=6371008.8
la=np.interp(t,pos.unix_s,pos.lat); lo=np.interp(t,pos.unix_s,pos.lon); hh=np.interp(t,pos.unix_s,pos.h)
dn=np.radians(la-gt.LatitudeDegrees)*R; de=np.radians(lo-gt.LongitudeDegrees)*R*np.cos(np.radians(gt.LatitudeDegrees))
n=len(t); 
for a,b in [(0,n//4),(n//4,n//2),(n//2,3*n//4),(3*n//4,n)]:
    print('kvartal median dn %.2f de %.2f du %.2f  |h| %.2f'%(np.median(dn[a:b]),np.median(de[a:b]),np.median(hh[a:b]-gt.AltitudeMeters[a:b]),np.median(np.hypot(dn,de)[a:b])))
