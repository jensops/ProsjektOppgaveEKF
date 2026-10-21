"""
Sveip av IMU-stoy og bias-modell i NavEKF15 (prosesstoyen), en parameter om gangen rundt
standardverdiene, pa det tett koblede filteret slik det brukes i innsendingen (basestasjon, to runder).

    python sdc2023_ekf/sweep_imu.py                      # hver 3. cachede treningstur, forste 600 s
    python sdc2023_ekf/sweep_imu.py --step 1 --tmax 0    # alle turer, hele turen

Viser en fremdriftslinje underveis og en linje per ferdig verdi. Resultat: sweep_imu.csv (en rad per
tur og verdi) og sweep_imu_oppsummering.csv.
"""
import argparse
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dgnss  # noqa: E402
import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
d2r = np.pi / 180.0

# (parameter i NavEKF15, enhet i tabellen, faktor til filterets enhet, standardverdi, verdier som testes)
SWEEP = [
    ("aNoiseSigma_mps2", "m/s2", 1.0, 0.5, [0.05, 0.1, 0.25, 1.0, 2.0]),       # hvit stoy, akselerometer
    ("wNoiseSigma_rps", "deg/s", d2r, 0.1, [0.01, 0.03, 0.3, 1.0]),            # hvit stoy, gyro
    ("aMarkovSigma_mps2", "m/s2", 1.0, 0.1, [0.01, 0.03, 0.3, 1.0]),           # akselerometerbias: storrelse
    ("aMarkovTau_s", "s", 1.0, 100.0, [10.0, 1000.0]),                         # akselerometerbias: tidskonstant
    ("wMarkovSigma_rps", "deg/s", d2r, 0.015, [0.0015, 0.005, 0.05, 0.15]),    # gyrobias: storrelse
    ("wMarkovTau_s", "s", 1.0, 50.0, [5.0, 500.0]),                            # gyrobias: tidskonstant
    ("aBiasSigma_Init_mps2", "m/s2", 1.0, 0.981, [0.1, 3.0]),                  # akselerometerbias: startusikkerhet
    ("wBiasSigma_Init_rps", "deg/s", d2r, 1.0, [0.1, 5.0]),                    # gyrobias: startusikkerhet
]
BASELINE = "standard"


def job(a):
    name, params, trip, phone, tmax = a
    P, S = tc.load_trip(ROOT, trip, phone)
    try:  # basestasjonskorreksjon; malinger uten korreksjon beholdes ukorrigert (som make_submission.py)
        S = dgnss.with_base(ROOT, trip, phone, P, S, keep_uncorrected=True)
    except Exception:
        pass
    E = sdc.evaluate(P, tc.run_filter_tc(P, S, params, tmax), tmax)
    return name, trip, phone, E["score_ekf"]


def bar(done, total, t0, width=30):
    f = done / total
    el = time.time() - t0
    eta = el / done * (total - done) if done else 0.0
    return f"[{'#' * int(f * width):<{width}s}] {done}/{total} {100 * f:3.0f} %  brukt {el / 60:4.1f} min  igjen ca. {eta / 60:4.1f} min"


def summary_line(label, s, base):
    d = s - base
    return (f"{label:34s} snitt {np.nanmean(s):5.2f}  median {np.nanmedian(s):5.2f}  endring {np.nanmean(d):+6.3f}  "
            f"bedre {(d < -0.02).sum():2d}  verre {(d > 0.02).sum():2d}  feilet {np.isnan(s).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=600.0, help="sekunder per tur (0 = hele turen)")
    ap.add_argument("--step", type=int, default=3, help="bruk hver N-te tur")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    tmax = args.tmax if args.tmax > 0 else None
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))][::args.step]

    configs = [(BASELINE, {})]
    for key, unit, fac, default, values in SWEEP:
        configs += [(f"{key} = {v:g} {unit} (std {default:g})", {key: v * fac}) for v in values]
    jobs = [(name, params, t, p, tmax) for name, params in configs for t, p in runs]
    print(f"{len(configs)} innstillinger x {len(runs)} turer = {len(jobs)} kjoringer, {args.workers} prosesser", flush=True)

    tty = sys.stdout.isatty()
    res = {name: {} for name, _ in configs}
    pending = []  # innstillinger som er ferdige for standard er ferdig
    t0 = time.time()

    def report(name):
        base = np.array([res[BASELINE][tuple(r)] for r in runs])
        s = np.array([res[name][tuple(r)] for r in runs])
        print(("\r" + " " * 110 + "\r" if tty else "") + summary_line(name, s, base), flush=True)

    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            name, trip, phone, score = f.result()
            res[name][(trip, phone)] = score
            if len(res[name]) == len(runs):
                pending.append(name)
            if len(res[BASELINE]) == len(runs):
                for nm in pending:
                    report(nm)
                pending = []
            if tty:
                print("\r" + bar(k, len(jobs), t0), end="", flush=True)
            elif k % 10 == 0 or k == len(jobs):
                print(bar(k, len(jobs), t0), flush=True)
    if tty:
        print()

    rows = [dict(innstilling=name, trip=t, phone=p, score=res[name][(t, p)]) for name, _ in configs for t, p in runs]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "sweep_imu.csv"), index=False)
    base = np.array([res[BASELINE][tuple(r)] for r in runs])
    out = []
    print(f"\nOppsummering ({len(runs)} turer, {'hele turen' if tmax is None else f'forste {tmax:.0f} s'}, score = snitt av P50 og P95 per tur):")
    for name, _ in configs:
        s = np.array([res[name][tuple(r)] for r in runs])
        print(summary_line(name, s, base))
        d = s - base
        out.append(dict(innstilling=name, snitt=np.nanmean(s), median=np.nanmedian(s), endring=np.nanmean(d),
                        bedre=int((d < -0.02).sum()), verre=int((d > 0.02).sum()), feilet=int(np.isnan(s).sum())))
    pd.DataFrame(out).round(3).to_csv(os.path.join(HERE, "sweep_imu_oppsummering.csv"), index=False)


if __name__ == "__main__":
    main()
