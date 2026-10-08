"""
Kvalitetssjekk av baerebolgefasen i device_gnss.csv: endringen i fasen fra ett sekund til
det neste (TDCP) sammenlignes med hvor langt bilen faktisk flyttet seg mot satellitten
ifolge fasit. Viser hvor presis fasen er, sammenlignet med pseudoavstand og Doppler.

    python sdc2023_ekf/check_tdcp.py [tur] [telefon]
"""
import os
import sys

import numpy as np
import pandas as pd

import sdc2023 as sdc
import insgnss_tools.BasicKinematics as bk

C, OMGE = 299792458.0, 7.2921151467e-5
trip = sys.argv[1] if len(sys.argv) > 1 else "2020-12-10-22-52-us-ca-sjc-c"
phone = sys.argv[2] if len(sys.argv) > 2 else "pixel5"
d = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train", trip, phone)
cols = ["utcTimeMillis", "Svid", "ConstellationType", "SignalType", "Cn0DbHz", "SvElevationDegrees",
        "AccumulatedDeltaRangeMeters", "AccumulatedDeltaRangeState", "AccumulatedDeltaRangeUncertaintyMeters",
        "RawPseudorangeMeters", "PseudorangeRateMetersPerSecond", "SvClockBiasMeters", "SvClockDriftMetersPerSecond",
        "IonosphericDelayMeters", "TroposphericDelayMeters",
        "SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters"]
g = pd.read_csv(os.path.join(d, "device_gnss.csv"), usecols=cols)
gt = pd.read_csv(os.path.join(d, "ground_truth.csv")).drop_duplicates("UnixTimeMillis").set_index("UnixTimeMillis")
g = g.join(gt[["LatitudeDegrees", "LongitudeDegrees", "AltitudeMeters", "SpeedMps"]], on="utcTimeMillis").dropna(subset=["LatitudeDegrees", "SvPositionXEcefMeters"])
ep = g.drop_duplicates("utcTimeMillis")
xyz = {t: bk.D2E(np.array([np.radians(a), np.radians(b), h])) for t, a, b, h in zip(ep.utcTimeMillis, ep.LatitudeDegrees, ep.LongitudeDegrees, ep.AltitudeMeters)}
rx = np.array([xyz[t] for t in g.utcTimeMillis])
sv = g[cols[-3:]].to_numpy()
g["rho"] = np.linalg.norm(sv - rx, axis=1) + OMGE * (sv[:, 0] * rx[:, 1] - sv[:, 1] * rx[:, 0]) / C
# det som skal vaere likt geometrisk avstand + mottakerklokke:
g["ph"] = g.AccumulatedDeltaRangeMeters + g.SvClockBiasMeters - g.TroposphericDelayMeters + g.IonosphericDelayMeters  # fasen far motsatt fortegn pa ionosfaeren
g["pr"] = g.RawPseudorangeMeters + g.SvClockBiasMeters - g.TroposphericDelayMeters - g.IonosphericDelayMeters
st = g.AccumulatedDeltaRangeState.fillna(0).astype(int)
g["ph_ok"] = ((st & 1) == 1) & ((st & 2) == 0) & ((st & 4) == 0) & np.isfinite(g.AccumulatedDeltaRangeMeters) & (g.AccumulatedDeltaRangeMeters != 0)
g = g.sort_values(["ConstellationType", "Svid", "SignalType", "utcTimeMillis"])
key = ["ConstellationType", "Svid", "SignalType"]
dt = g.groupby(key).utcTimeMillis.diff() / 1000.0
one = (dt > 0.5) & (dt < 1.5)
g["d_ph"] = g.groupby(key).ph.diff() - g.groupby(key).rho.diff()
g["d_pr"] = g.groupby(key).pr.diff() - g.groupby(key).rho.diff()
g["ph_pair"] = g.ph_ok & g.groupby(key).ph_ok.shift(1, fill_value=False) & one
g["pr_pair"] = one & np.isfinite(g.d_pr)
rs = lambda x: 1.4826 * np.median(np.abs(x))
print(f"{trip}/{phone}")
print(f"Andel malinger med gyldig fase (ingen brudd/nullstilling): {100 * g.ph_ok.mean():.0f} %, gyldige par av pafolgende sekunder: {100 * g.ph_pair.mean():.0f} %\n")
rows = []
for sig, s in g[g.Cn0DbHz >= 20].groupby("SignalType"):
    a = s[s.ph_pair].copy()
    a["r"] = a.d_ph - a.groupby("utcTimeMillis").d_ph.transform("median")  # fjern endring i mottakerklokke
    a = a[a.groupby("utcTimeMillis").r.transform("size") >= 3]
    b = s[s.pr_pair].copy()
    b["r"] = b.d_pr - b.groupby("utcTimeMillis").d_pr.transform("median")
    b = b[b.groupby("utcTimeMillis").r.transform("size") >= 3]
    if len(a) < 200:
        rows.append(dict(signal=sig, par_med_fase=len(a)))
        continue
    rows.append(dict(signal=sig, par_med_fase=len(a), andel_gyldig_pct=100 * s.ph_pair.mean(),
                     fase_typisk_m=rs(a.r), fase_over_10cm_pct=100 * (a.r.abs() > 0.1).mean(), fase_over_1m_pct=100 * (a.r.abs() > 1).mean(),
                     pseudoavstand_typisk_m=rs(b.r)))
pd.set_option("display.width", 220)
print("Feil i ENDRINGEN fra ett sekund til det neste, mot fasit (robust standardavvik):")
print(pd.DataFrame(rows).set_index("signal").round(3).to_string())
