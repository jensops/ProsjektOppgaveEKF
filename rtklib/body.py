import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
from rtklib_eval import read_pos
d=sys.argv[2]
gt=pd.read_csv(d+'/ground_truth.csv'); t=gt.UnixTimeMillis.values/1000
R=6371008.8; c=np.cos(np.radians(gt.LatitudeDegrees.values)); br=np.radians(gt.BearingDegrees.values); mv=gt.SpeedMps.values>5
pos=read_pos(sys.argv[1])
dn=np.radians(np.interp(t,pos.unix_s,pos.lat)-gt.LatitudeDegrees)*R; de=np.radians(np.interp(t,pos.unix_s,pos.lon)-gt.LongitudeDegrees)*R*c
a=dn*np.cos(br)+de*np.sin(br); x=-dn*np.sin(br)+de*np.cos(br)
print('%s: langs %.2f tvers %.2f (fart>5)  |h| P50 %.2f'%(sys.argv[1].split('/')[-1],np.median(a[mv]),np.median(x[mv]),np.median(np.hypot(dn,de))))
