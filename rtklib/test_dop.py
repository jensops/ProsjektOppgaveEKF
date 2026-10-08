"""Test av doppler-modellen i rtkpos.dopres mot fasit: residual per satellitt nar posisjon og hastighet settes til fasit."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
run_dir = os.path.join(HERE, "pyruns", "_test"); os.makedirs(run_dir, exist_ok=True)
open(os.path.join(run_dir, "__ppk_config.py"), "w").write(open(os.path.join(HERE, "config_phone_base.py")).read() + "\nuse_doppler=True\n")
sys.path.insert(0, os.path.join(HERE, "rtklib-py", "src")); sys.path.insert(0, run_dir); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import __ppk_config as cfg, rinex as rn, rtkcmn as gn
from rtkpos import rtkinit
from ephemeris import satposs, seleph
from rtkcmn import rCST, uGNSS, sat2freq
phone = sys.argv[1] if len(sys.argv) > 1 else "pixel5"
T = "2020-12-10-22-52-us-ca-sjc-c"
gn.tracelevel(0)
nav = rtkinit(cfg)
rov = rn.rnx_decode(cfg); rov.decode_obsfile(nav, os.path.join(HERE, "work", f"{T}__{phone}", "rover_adru03.obs"), None)
rov.decode_nav(os.path.join(HERE, "base", "2020345", "brdc.rnx"), nav)
gt = pd.read_csv(os.path.join(HERE, "..", "smartphone-decimeter-2023/sdc2023/train", T, phone, "ground_truth.csv"))
tg = gt.UnixTimeMillis.values / 1000.0
rows = []
for obs in rov.obslist[::3]:
    wk, sec = gn.time2gpst(obs.t); tu = 315964800 + wk * 604800 + sec - 18
    k = np.argmin(abs(tg - tu))
    if abs(tg[k] - tu) > 0.6: continue
    g = gt.iloc[k]
    llh = np.array([np.radians(g.LatitudeDegrees), np.radians(g.LongitudeDegrees), g.AltitudeMeters])
    rr = gn.pos2ecef(llh)
    b = np.radians(g.BearingDegrees); v_enu = np.array([g.SpeedMps * np.sin(b), g.SpeedMps * np.cos(b), 0.0])
    vr = gn.xyz2enu(llh).T @ v_enu
    rs, var, dts, svh = satposs(obs, nav)
    z = {}
    for i, sat in enumerate(obs.sat):
        if rs[i, 0] == 0: continue
        r, e = gn.geodist(rs[i, 0:3], rr); az, el = gn.satazel(llh, e)
        if el < np.radians(15): continue
        eph = seleph(nav, obs.t, sat); sys_ = nav.sysprn[sat][0]
        drift = eph.gamn if sys_ == uGNSS.GLO else eph.f1
        vs = rs[i, 3:6]
        rate = e @ (vs - vr) + rCST.OMGE / rCST.CLIGHT * (vs[1] * rr[0] + rs[i, 1] * vr[0] - vs[0] * rr[1] - rs[i, 0] * vr[1])
        for f in range(2):
            if obs.D[i, f] == 0 or obs.S[i, f] < 25: continue
            lam = rCST.CLIGHT / sat2freq(sat, f, nav)
            z[(sat, f)] = (-obs.D[i, f] * lam - (rate - rCST.CLIGHT * drift), sys_, np.degrees(el), g.SpeedMps, obs.S[i, f])
    if len(z) < 5: continue
    med = np.median([a[0] for a in z.values()])  # mottakerens klokkedrift
    for (sat, f), a in z.items():
        rows.append(dict(sat=sat, f=f, sys=a[1], res=a[0] - med, el=a[2], speed=a[3], cn0=a[4], clk=med))
d = pd.DataFrame(rows)
print(phone, len(d), "malinger. Mottakerens klokkedrift (median): %.2f m/s" % d.clk.median())
print(d.groupby(["sys", "f"]).res.agg(["size", "mean", "median", "std", lambda x: np.median(abs(x))]).round(3).rename(columns={"<lambda_0>": "med_abs"}))
print("\nkjorer (fart>5) vs star stille (fart<0.5), median |res|:", d[d.speed > 5].res.abs().median().round(3), d[d.speed < 0.5].res.abs().median().round(3))
