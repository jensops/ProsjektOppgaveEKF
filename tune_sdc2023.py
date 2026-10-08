"""
Tuner stoyparametrene i NavEKF15 mot fasit pa SDC2023 (train).

Turene deles (med fast seed) i et tuningsett og et valideringssett som ikke
brukes under tuning. Malet er GSDC-score per tur (snitt av P50 og P95 av
horisontal feil), med tak pa CAP slik at enkeltturer som divergerer ikke
dominerer. Optimering: koordinatsok i log-rom over stoyparametrene.

Kjores fra rota av repoet (krever sdc2023_batch_results.csv):
    python tune_sdc2023.py [--n-tune 30] [--n-hold 40] [--tmax 500] [--max-evals 60]
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import sdc2023 as sdc

CAP = 15.0  # tak pa score per tur i malfunksjonen [m]

# Parametere som tunes: (grense_lav, grense_hoy)
BOUNDS = {
    "rNoiseSigma_NE_m": (0.5, 30.0),
    "rNoiseSigma_D_m": (1.0, 50.0),
    "vNoiseSigma_NE_mps": (0.03, 3.0),
    "vNoiseSigma_D_mps": (0.05, 5.0),
    "aNoiseSigma_mps2": (0.02, 5.0),
    "wNoiseSigma_rps": (1e-4, 0.05),
    "measGateChi2": (10.0, 200.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="smartphone-decimeter-2023/sdc2023/train")
    ap.add_argument("--cache", default="sdc2023_cache")
    ap.add_argument("--n-tune", type=int, default=30)
    ap.add_argument("--n-hold", type=int, default=40)
    ap.add_argument("--tmax", type=float, default=500.0, help="sekunder per tur under tuning")
    ap.add_argument("--max-evals", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prep-workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv("sdc2023_batch_results.csv")
    df = df[df["score_wls"].notna() & (df["score_wls"] < 15)]
    runs = list(zip(df["trip"], df["phone"]))
    random.Random(args.seed).shuffle(runs)
    tune_runs = runs[: args.n_tune]
    hold_runs = runs[args.n_tune: args.n_tune + args.n_hold]
    print(f"Tuningsett: {len(tune_runs)} turer, valideringssett: {len(hold_runs)} turer", flush=True)

    # Forbehandling (fyller disk-cache). Faerre arbeidere: CSV-ene er store.
    t0 = time.time()
    jobs = [(args.root, t, p, args.cache) for t, p in tune_runs + hold_runs]
    with ProcessPoolExecutor(args.prep_workers) as ex:
        for k, name in enumerate(ex.map(sdc.prep_job, jobs), 1):
            print(f"  forbehandlet {k}/{len(jobs)}: {name}", flush=True)
    print(f"Forbehandling ferdig ({time.time() - t0:.0f} s)", flush=True)

    def paths(rs):
        return [os.path.join(args.cache, f"{t}__{p}.npz") for t, p in rs]

    tune_paths, hold_paths = paths(tune_runs), paths(hold_runs)

    with ProcessPoolExecutor(args.workers) as ex:
        def per_trip(ps, params, tmax):
            res = list(ex.map(sdc.trip_score, [(p, params, tmax) for p in ps]))
            return np.array([r[0] for r in res]), np.array([r[1] for r in res])

        def objective(params, ps, tmax):
            s, _ = per_trip(ps, params, tmax)
            return float(np.mean(np.where(np.isfinite(s), np.minimum(s, CAP), CAP)))

        # Startverdier: dagens standard
        from insgnss_tools.NavEKF15 import NavEKF15
        ref = NavEKF15()
        x = {k: float(sdc.DEFAULT_PARAMS.get(k, getattr(ref, k))) for k in BOUNDS}
        best = objective(x, tune_paths, args.tmax)
        print(f"\nStart: mal={best:.3f} m  {x}", flush=True)

        evals, factor = 1, 2.0
        while factor > 1.2 and evals < args.max_evals:
            improved = False
            for name, (lo, hi) in BOUNDS.items():
                for mult in (factor, 1.0 / factor):
                    cand = float(np.clip(x[name] * mult, lo, hi))
                    if cand == x[name]:
                        continue
                    trial = dict(x, **{name: cand})
                    val = objective(trial, tune_paths, args.tmax)
                    evals += 1
                    flag = "  <-- bedre" if val < best - 1e-3 else ""
                    print(f"[{evals:3d}] {name}={cand:.4g}: mal={val:.3f}{flag}", flush=True)
                    if val < best - 1e-3:
                        x, best, improved = trial, val, True
                        break
                if evals >= args.max_evals:
                    break
            if not improved:
                factor = factor ** 0.5
                print(f"  ingen forbedring, mindre steg (faktor {factor:.2f})", flush=True)

        json.dump(x, open("sdc2023_tuned_params.json", "w"), indent=2)
        print(f"\nTunet: mal={best:.3f} m (pa {args.tmax:.0f} s per tur)\n{json.dumps(x, indent=2)}", flush=True)

        # Validering pa hele turer, standard mot tunet, tuningsett og valideringssett
        base_params = {k: sdc.DEFAULT_PARAMS.get(k, getattr(ref, k)) for k in BOUNDS}
        rows = []
        print("\n=== VALIDERING (hele turer) ===", flush=True)
        for label, ps, rs in (("tuningsett", tune_paths, tune_runs), ("valideringssett", hold_paths, hold_runs)):
            s_def, s_wls = per_trip(ps, base_params, None)
            s_tun, _ = per_trip(ps, x, None)
            for (t, p), a, b, c in zip(rs, s_wls, s_def, s_tun):
                rows.append(dict(set=label, trip=t, phone=p, wls=a, ekf_standard=b, ekf_tunet=c))
            cap = lambda v: np.where(np.isfinite(v), np.minimum(v, CAP), CAP)
            print(f"{label:16s} n={len(rs)}  median: WLS={np.nanmedian(s_wls):.2f} standard={np.nanmedian(s_def):.2f} "
                  f"tunet={np.nanmedian(s_tun):.2f} | snitt(tak {CAP:.0f}): WLS={cap(s_wls).mean():.2f} "
                  f"standard={cap(s_def).mean():.2f} tunet={cap(s_tun).mean():.2f} | "
                  f"bedre enn WLS: standard={(s_def < s_wls).sum()} tunet={(s_tun < s_wls).sum()}", flush=True)
        pd.DataFrame(rows).to_csv("sdc2023_tuning_results.csv", index=False)
        print("Detaljer per tur i sdc2023_tuning_results.csv", flush=True)


if __name__ == "__main__":
    main()
