"""
Les en RTKLIB .pos-fil og sammenlign med fasit (ground_truth.csv) og WLS-baseline.

    python rtklib_eval.py TRIP PHONE [--pos rtklib/work/TRIP__PHONE/ppk.pos]
"""
import argparse
import os

import numpy as np
import pandas as pd

import sdc2023 as sdc

GPS_UNIX_OFFSET_S = 315964800.0  # 1980-01-06 i Unix-tid
LEAP_S = 18.0                    # GPS-UTC siden 2017


def read_pos(path):
    """RTKLIB .pos (llh, hms, gpst) -> DataFrame med unix_s, lat, lon, h, Q, ns, (vn, ve, vu)."""
    rows = []
    for line in open(path):
        if line.startswith("%") or not line.strip():
            continue
        f = line.split()
        t = pd.Timestamp(f"{f[0].replace('/', '-')} {f[1]}").value / 1e9 - LEAP_S  # GPST -> UTC
        r = dict(unix_s=t, lat=float(f[2]), lon=float(f[3]), h=float(f[4]), Q=int(f[5]), ns=int(f[6]))
        if len(f) >= 18:
            r.update(vn=float(f[15]), ve=float(f[16]), vu=float(f[17]))
        rows.append(r)
    return pd.DataFrame(rows)


def horiz_err(lat_deg, lon_deg, gt_lat_deg, gt_lon_deg):
    """Horisontal avstand [m] (lokal flat-jord-tilnaerming, ok for sma avvik)."""
    R = 6371008.8
    dn = np.radians(lat_deg - gt_lat_deg) * R
    de = np.radians(lon_deg - gt_lon_deg) * R * np.cos(np.radians(gt_lat_deg))
    return np.hypot(dn, de)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trip")
    ap.add_argument("phone")
    ap.add_argument("--root", default="smartphone-decimeter-2023/sdc2023/train")
    ap.add_argument("--pos", default=None)
    args = ap.parse_args()
    pos_path = args.pos or os.path.join("rtklib", "work", f"{args.trip}__{args.phone}", "ppk.pos")
    d = os.path.join(args.root, args.trip, args.phone)

    pos = read_pos(pos_path)
    gt = pd.read_csv(os.path.join(d, "ground_truth.csv"))
    t_gt = gt["UnixTimeMillis"].to_numpy() / 1000.0
    gl, gn = gt["LatitudeDegrees"].to_numpy(), gt["LongitudeDegrees"].to_numpy()

    # RTKLIB-epoker ligger pa hele GPS-sekunder, fasit pa telefonens epoker -> interpoler
    lat = np.interp(t_gt, pos.unix_s, pos.lat, left=np.nan, right=np.nan)
    lon = np.interp(t_gt, pos.unix_s, pos.lon, left=np.nan, right=np.nan)
    h_rtk = horiz_err(lat, lon, gl, gn)

    gnss = pd.read_csv(os.path.join(d, "device_gnss.csv"),
                       usecols=["utcTimeMillis", "WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"])
    w = gnss.groupby("utcTimeMillis").first()
    import insgnss_tools.BasicKinematics as bk
    wl = np.array([bk.E2D(x) for x in w.to_numpy()]) * np.array([sdc.r2d, sdc.r2d, 1.0])
    tw = w.index.to_numpy() / 1000.0
    h_wls = horiz_err(np.interp(t_gt, tw, wl[:, 0]), np.interp(t_gt, tw, wl[:, 1]), gl, gn)

    q = pos.Q.value_counts().sort_index().to_dict()
    print(f"RTKLIB-epoker: {len(pos)}, kvalitet (1=fix, 2=float, 5=single): {q}")
    for name, h in [("WLS", h_wls), ("RTKLIB", h_rtk)]:
        hh = h[np.isfinite(h)]
        print(f"{name:7s} P50={np.percentile(hh, 50):5.2f} m  P95={np.percentile(hh, 95):6.2f} m  "
              f"score={sdc.gsdc_score(h):5.2f} m  (n={len(hh)})")


if __name__ == "__main__":
    main()
