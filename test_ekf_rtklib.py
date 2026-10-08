"""
Eksperiment: mat NavEKF15 med RTKLIB-posisjoner (PPK float mot CORS-base) i
stedet for telefonens WLS-posisjoner. Doppler-hastighet, IMU og resten av
oppsettet er som i sdc2023.py.

    python test_ekf_rtklib.py [TRIP PHONE] [--pos rtklib/work/TRIP__PHONE/ppk.pos] [--rsig 1.5 3.0 5.0]
"""
import argparse
import os

import numpy as np
import pandas as pd

import sdc2023 as sdc
from rtklib_eval import read_pos


def with_rtklib_positions(P, pos, t0_unix):
    """Kopi av P der posisjonsmalingene (rB) erstattes med RTKLIB-losningen interpolert til GNSS-epokene."""
    t_ep = P["t_gnss"] + t0_unix
    ts = pos.unix_s.to_numpy()
    lat = np.interp(t_ep, ts, np.radians(pos.lat.to_numpy()), left=np.nan, right=np.nan)
    lon = np.interp(t_ep, ts, np.radians(pos.lon.to_numpy()), left=np.nan, right=np.nan)
    h = np.interp(t_ep, ts, pos.h.to_numpy(), left=np.nan, right=np.nan)
    # Ikke interpoler over hull i RTKLIB-losningen (> 1.5 s til naermeste epoke)
    gap = np.abs(t_ep[:, None] - ts[None, :]).min(axis=1) > 1.5 if len(ts) < 20000 else np.zeros(len(t_ep), bool)
    lat[gap] = np.nan
    Q = dict(P)
    rB = P["rB"].copy()
    rB[:, P["i_gnss"]] = np.vstack([lat, lon, h])
    Q["rB"] = rB
    return Q


def main():
    ap = argparse.ArgumentParser()
    # Standardverdier: den ene turen som er satt opp med RTKLIB sa langt (se rtklib/work/)
    ap.add_argument("trip", nargs="?", default="2020-12-10-22-52-us-ca-sjc-c")
    ap.add_argument("phone", nargs="?", default="pixel5")
    ap.add_argument("--root", default="smartphone-decimeter-2023/sdc2023/train")
    ap.add_argument("--cache", default="sdc2023_cache")
    ap.add_argument("--pos", default=None)
    ap.add_argument("--rsig", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0])
    args = ap.parse_args()

    P = sdc.prepare_cached(args.root, args.trip, args.phone, args.cache)
    gt = pd.read_csv(os.path.join(args.root, args.trip, args.phone, "ground_truth.csv"))
    t0_unix = gt["UnixTimeMillis"].iloc[0] / 1000.0 - P["t_gt"][0]
    pos = read_pos(args.pos or os.path.join("rtklib", "work", f"{args.trip}__{args.phone}", "ppk.pos"))

    E = sdc.evaluate(P, sdc.run_filter(P))
    print(f"WLS alene {E['score_wls']:.2f} m | EKF med WLS (standard) {E['score_ekf']:.2f} m")
    Q = with_rtklib_positions(P, pos, t0_unix)
    for rs in args.rsig:
        E = sdc.evaluate(Q, sdc.run_filter(Q, dict(rNoiseSigma_NE_m=rs, rNoiseSigma_D_m=2 * rs)))
        print(f"EKF med RTKLIB, rNoiseSigma_NE={rs:4.1f} m: score {E['score_ekf']:.2f} m "
              f"(P50 {np.nanpercentile(E['h_ekf'], 50):.2f}, P95 {np.nanpercentile(E['h_ekf'], 95):.2f})")
    # RTKLIB alene pa samme evalueringsvindu som EKF-en
    sel_t = E["tg"] + t0_unix
    lat = np.interp(sel_t, pos.unix_s, pos.lat)
    lon = np.interp(sel_t, pos.unix_s, pos.lon)
    from rtklib_eval import horiz_err
    print(f"RTKLIB alene (samme vindu): score {sdc.gsdc_score(horiz_err(lat, lon, E['ref_deg'][:, 0], E['ref_deg'][:, 1])):.2f} m")


if __name__ == "__main__":
    main()
