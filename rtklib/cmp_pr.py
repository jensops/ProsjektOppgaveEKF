import sys, numpy as np, pandas as pd
T,ph,obs=sys.argv[1],sys.argv[2],sys.argv[3]
g=pd.read_csv(f'smartphone-decimeter-2023/sdc2023/train/{T}/{ph}/device_gnss.csv')
rows=[]; hdr=True; t=None
for l in open(obs):
    if hdr:
        hdr='END OF HEADER' not in l; continue
    if l[0]=='>':
        f=l.split(); sec=float(f[6]); t=pd.Timestamp(f'{f[1]}-{f[2]}-{f[3]} {f[4]}:{f[5]}:00').value/1e9+sec-18; continue
    sat=l[:3]; c1=l[3:17].strip(); c5=l[67:81].strip() if len(l)>81 else ''
    if c1 and float(c1)>0: rows.append((t,sat,'1',float(c1)))
    if c5 and float(c5)>0: rows.append((t,sat,'5',float(c5)))
r=pd.DataFrame(rows,columns=['t','sat','f','C'])
r['k']=(r.t).round().astype('int64')
print('RINEX t:',r.t.iloc[0],' Google t:',g.utcTimeMillis.iloc[0])
sysmap={1:'G',3:'R',6:'E'}
g=g[g.ConstellationType.isin(sysmap)].copy()
g['sat']=g.ConstellationType.map(sysmap)+g.Svid.map(lambda s:f'{int(s):02d}')
g['f']=np.where(g.SignalType.str.contains('L5|E5'),'5','1')
g['k']=(g.utcTimeMillis/1000).round().astype('int64'); m=r.merge(g,on=['k','sat','f'])
m['d']=m.C-m.RawPseudorangeMeters
m['d0']=m.d-m.groupby(['utcTimeMillis'])['d'].transform('median')
print('par:',len(m),' av RINEX',len(r),' Google',len(g))
print(m.groupby(m.sat.str[0]+m.f)['d0'].describe()[['count','mean','std','min','max']].round(3))
ok=m.d0.abs()<50
print('helning d0 mot range-rate [s]:', np.polyfit(m.PseudorangeRateMetersPerSecond[ok],m.d0[ok],1)[0], ' korr', np.corrcoef(m.d0[ok],m.PseudorangeRateMetersPerSecond[ok])[0,1].round(3))
print('felles ledd d per epoke (median) forste/siste:', m.groupby('utcTimeMillis').d.median().iloc[[0,-1]].values)
m.to_pickle('rtklib/cmp_pr.pkl')
