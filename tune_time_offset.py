"""
Sok etter konstant tidsforskyvning mellom IMU (systemklokke) og GNSS per tur,
etter Motooka (NAVIGATION 2026, sek. 2.3 / Algoritme 1): kjor filteret for en
rekke kandidater dt og velg den som minimerer RMS av posisjonskorreksjonene
K*y (sdc2023.correction_rms). Malfunksjonen bruker IKKE fasit, sa metoden kan
brukes pa test-turer; GSDC-score mot fasit regnes ut ved siden av bare for a
sjekke at minimum i J faktisk sammenfaller med best score.

Kjores fra rota av repoet (bruker sdc2023_cache/):
    python tune_time_offset.py --sweep TRIP PHONE          # full kurve for en tur (som fig. 4)
    python tune_time_offset.py [--phones mi8,pixel5] [--workers 10]   # alle cachede turer
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import sdc2023 as sdc

COARSE = np.round(np.arange(-0.4, 1.0001, 0.1), 3)  # grovt rutenett [s]
FINE_STEP = 0.02                                     # fint rutenett rundt grovt minimum [s] (som i artikkelen)


def load(path):
    return sdc.load_cached(path)


def eval_offset(P, dt, t_max_s=None):
    Q = sdc.shift_imu(P, dt)
    est = sdc.run_filter(Q, t_max_s=t_max_s)
    E = sdc.evaluate(Q, est, t_max_s)
    return sdc.correction_rms(est), E["score_ekf"], E["score_wls"]


def search(path, t_max_s=None):
    """Grovt + fint rutenett. Returnerer rad med beste dt (etter J) og score ved dt=0 / dt_best / beste score."""
    P = load(path)
    res = {}
    for dt in COARSE:
        res[float(dt)] = eval_offset(P, float(dt), t_max_s)
    J = {dt: r[0] for dt, r in res.items() if np.isfinite(r[0])}
    dt0 = min(J, key=J.get)
    for dt in np.round(dt0 + FINE_STEP * np.arange(-4, 5), 3):
        if float(dt) not in res:
            res[float(dt)] = eval_offset(P, float(dt), t_max_s)
    J = {dt: r[0] for dt, r in res.items() if np.isfinite(r[0])}
    dt_best = min(J, key=J.get)
    S = {dt: r[1] for dt, r in res.items() if np.isfinite(r[1])}
    dt_oracle = min(S, key=S.get)
    trip, phone = os.path.basename(path)[:-4].split("__")
    return dict(trip=trip, phone=phone, score_wls=res[0.0][2],
                J_0=res[0.0][0], score_0=res[0.0][1],
                dt_best=dt_best, J_best=res[dt_best][0], score_best=res[dt_best][1],
                dt_oracle=dt_oracle, score_oracle=res[dt_oracle][1])


def _job(a):
    return search(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="sdc2023_cache")
    ap.add_argument("--sweep", nargs=2, metavar=("TRIP", "PHONE"))
    ap.add_argument("--phones", default=None, help="kommaseparert liste, f.eks. mi8,pixel5")
    ap.add_argument("--tmax", type=float, default=None, help="begrens antall sekunder per tur")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="sdc2023_time_offset.csv")
    args = ap.parse_args()

    if args.sweep:
        P = load(os.path.join(args.cache, f"{args.sweep[0]}__{args.sweep[1]}.npz"))
        grid = np.round(np.arange(-0.2, 0.6001, 0.05), 3)
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(eval_offset, [P] * len(grid), grid, [args.tmax] * len(grid)))
        print(f"{'dt [s]':>7} {'J [m]':>7} {'score [m]':>9}")
        for dt, (J, s, _) in zip(grid, res):
            print(f"{dt:7.2f} {J:7.3f} {s:9.2f}")
        return

    paths = sorted(glob.glob(os.path.join(args.cache, "*.npz")))
    if args.phones:
        keep = set(args.phones.split(","))
        paths = [p for p in paths if os.path.basename(p)[:-4].split("__")[1] in keep]
    print(f"{len(paths)} turer", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, row in enumerate(ex.map(_job, [(p, args.tmax) for p in paths]), 1):
            rows.append(row)
            print(f"[{k}/{len(paths)} {time.time() - t0:.0f}s] {row['trip']}/{row['phone']}: "
                  f"dt={row['dt_best']:+.2f}s  score {row['score_0']:.2f} -> {row['score_best']:.2f} m "
                  f"(orakel dt={row['dt_oracle']:+.2f}s: {row['score_oracle']:.2f} m)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    pd.set_option("display.width", 200)
    print(f"\nResultater i {args.out}")
    print(f"GSDC-score, median: dt=0: {df.score_0.median():.2f} m, dt valgt fra J: {df.score_best.median():.2f} m, "
          f"orakel: {df.score_oracle.median():.2f} m (WLS {df.score_wls.median():.2f} m)")
    print(f"Bedre med valgt dt pa {(df.score_best < df.score_0).sum()} av {len(df)} turer")
    print("\nPer telefon (median):")
    print(df.groupby("phone").agg(n=("trip", "size"), dt_min=("dt_best", "min"), dt_med=("dt_best", "median"),
                                  dt_max=("dt_best", "max"), score_0=("score_0", "median"),
                                  score_best=("score_best", "median"), score_wls=("score_wls", "median")).round(2).to_string())


if __name__ == "__main__":
    main()
