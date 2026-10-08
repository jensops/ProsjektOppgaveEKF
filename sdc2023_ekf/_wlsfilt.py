import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
import glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import sdc2023 as sdc

def doppler_check(P, win, thr):
    """Nye utliggere: WLS-posisjon minus integrert Doppler-hastighet skal vaere nesten konstant over korte tidsrom."""
    t=P['t_gnss']; r=P['r_wls_rad']; v=P['v_dop_ned']; R=6371008.8
    n=(r[:,0]-r[0,0])*R; e=(r[:,1]-r[0,1])*R*np.cos(r[0,0])
    vn=pd.Series(v[:,0]).interpolate(limit_direction='both').to_numpy(); ve=pd.Series(v[:,1]).interpolate(limit_direction='both').to_numpy()
    dt=np.diff(t,prepend=t[0])
    pn=np.cumsum(0.5*(vn+np.r_[vn[0],vn[:-1]])*dt); pe=np.cumsum(0.5*(ve+np.r_[ve[0],ve[:-1]])*dt)
    on=pd.Series(n-pn); oe=pd.Series(e-pe)
    mn=on.rolling(win,center=True,min_periods=3).median(); me=oe.rolling(win,center=True,min_periods=3).median()
    d=np.hypot(on-mn,oe-me).to_numpy()
    return d>thr

def job(a):
    path,win,thr=a
    P=sdc.load_cached(path); ig=P['i_gnss']
    if win:
        bad=doppler_check(P,win,thr); rB=P['rB'].copy(); rB[:,ig[bad]]=np.nan; P=dict(P); P['rB']=rB
        if not np.isfinite(rB[0,ig[P['start_ep']]]): return None
    used=np.isfinite(P['rB'][0,ig])
    tg=P['t_gt']; t=P['t_gnss']; R=6371008.8
    la=np.interp(t,tg,np.radians(P['lla_gt_deg'][:,0])); lo=np.interp(t,tg,np.radians(P['lla_gt_deg'][:,1]))
    h=np.hypot((P['r_wls_rad'][:,0]-la)*R,(P['r_wls_rad'][:,1]-lo)*R*np.cos(la))
    E=sdc.evaluate(P,sdc.run_filter(P))
    return E['score_ekf'], int(((h>30)&used).sum()), int(((h>15)&used).sum()), float((~used).mean()), E['h_ekf']

if __name__=="__main__":
    paths=sorted(glob.glob(os.path.join(sdc.REPO,'sdc2023_cache','*.npz')))
    with ProcessPoolExecutor(11) as ex:
        base=None
        for name,win,thr in [('dagens filter',0,0),('+doppler 15 s, 10 m',15,10),('+doppler 31 s, 10 m',31,10),('+doppler 31 s, 6 m',31,6),('+doppler 61 s, 10 m',61,10),('+doppler 61 s, 6 m',61,6)]:
            r=list(ex.map(job,[(p,win,thr) for p in paths])); nn=sum(x is None for x in r); r=[x if x is not None else (np.nan,0,0,0,np.array([np.nan])) for x in r]
            s=np.array([x[0] for x in r]); h=np.concatenate([x[4] for x in r]); h=h[np.isfinite(h)]
            if base is None: base=s
            print(f"{name:22s} median {np.nanmedian(s):.2f} snitt {np.nanmean(s):.2f} verste {np.nanmax(s):.1f} | samlet P50 {np.percentile(h,50):.2f} P95 {np.percentile(h,95):.2f} | sluppet inn >30 m: {sum(x[1] for x in r):4d}, >15 m: {sum(x[2] for x in r):4d} | forkastet {100*np.mean([x[3] for x in r]):.1f} % | bedre {int((s<base-0.005).sum())} verre {int((s>base+0.005).sum())} | start forkastet: {nn}",flush=True)
