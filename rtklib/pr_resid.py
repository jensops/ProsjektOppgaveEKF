"""Pseudoavstands-residual per satellitt mot fasit, som funksjon av retning relativt til bilen."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
import insgnss_tools.BasicKinematics as bk
T,ph=sys.argv[1],sys.argv[2]
d=f'smartphone-decimeter-2023/sdc2023/train/{T}/{ph}'
g=pd.read_csv(d+'/device_gnss.csv'); gt=pd.read_csv(d+'/ground_truth.csv')
gt=gt.drop_duplicates('UnixTimeMillis')
g=g.merge(gt[['UnixTimeMillis','LatitudeDegrees','LongitudeDegrees','AltitudeMeters','BearingDegrees','SpeedMps']],left_on='utcTimeMillis',right_on='UnixTimeMillis')
ep=g.drop_duplicates('utcTimeMillis')
xyz={t:bk.D2E(np.array([np.radians(a),np.radians(b),h])) for t,a,b,h in zip(ep.utcTimeMillis,ep.LatitudeDegrees,ep.LongitudeDegrees,ep.AltitudeMeters)}
rx=np.array([xyz[t] for t in g.utcTimeMillis])
sv=g[['SvPositionXEcefMeters','SvPositionYEcefMeters','SvPositionZEcefMeters']].to_numpy()
# Sagnac (jordrotasjon under signalets gangtid)
OMG=7.2921151467e-5; c=299792458.0
rho=np.linalg.norm(sv-rx,axis=1)+OMG*(sv[:,0]*rx[:,1]-sv[:,1]*rx[:,0])/c
g['res']=g.RawPseudorangeMeters+g.SvClockBiasMeters-g.IonosphericDelayMeters-g.TroposphericDelayMeters-g.IsrbMeters-rho
g=g[np.isfinite(g.res)&(g.Cn0DbHz>=20)].copy()
# fjern mottakerklokke: median per epoke og signaltype
g['res']-=g.groupby(['utcTimeMillis','SignalType'])['res'].transform('median')
g['n']=g.groupby(['utcTimeMillis','SignalType'])['res'].transform('size')
g=g[(g.n>=4)&(g.res.abs()<100)]
g['rel']=((g.SvAzimuthDegrees-g.BearingDegrees+180)%360)-180   # 0=rett foran, +90=hoyre, +-180=bak
mv=g[g.SpeedMps>3]
print(f'{T}/{ph}: {len(mv)} malinger (fart>3)')
print('\nstd av residual per signal [m]:'); print(mv.groupby('SignalType').res.agg(['size','std',lambda x: np.median(np.abs(x))*1.4826]).round(2).rename(columns={'<lambda_0>':'robust_std'}))
bins=[-180,-135,-90,-45,0,45,90,135,180]; lab=['bak-v','venstre-bak','venstre-foran','foran-v','foran-h','hoyre-foran','hoyre-bak','bak-h']
mv=mv.assign(sektor=pd.cut(mv.rel,bins,labels=lab))
for sig in ['GPS_L1_CA','GAL_E1_C_P','GPS_L5_Q','GAL_E5A_Q','GLO_G1_CA']:
    s=mv[mv.SignalType==sig]
    if len(s)<500: continue
    print(f'\n{sig}: median residual [m] / median C/N0 / antall, per sektor rundt bilen')
    print(s.groupby('sektor',observed=True).agg(med=('res','median'),mean=('res','mean'),cn0=('Cn0DbHz','median'),elev=('SvElevationDegrees','median'),n=('res','size')).round(2).T.to_string())
g.to_pickle(f'rtklib/resid_{ph}.pkl')
