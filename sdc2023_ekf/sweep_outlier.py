"""
Avvikende malinger: gradvis nedvekting (som na, robustK=1) mot a fjerne dem helt over en terskel
(Motooka 2026, lign. 24: 4 sigma). Tett koblet med basestasjon, hele turen.

    python sdc2023_ekf/sweep_outlier.py [--workers 11] [--step 3]

Resultat: sweep_outlier.csv (en rad per tur og variant).
"""
import argparse
import glob
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dgnss  # noqa: E402
import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402

ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
VARIANTS = {
    "myk k=1 (na)": dict(),
    "fjern > 4 sigma": dict(robustHard=True, robustK=4.0),
    "fjern > 3 sigma": dict(robustHard=True, robustK=3.0),
    "fjern > 2 sigma": dict(robustHard=True, robustK=2.0),
}


def job(a):
    trip, phone, name = a
    P, S = tc.load_trip(ROOT, trip, phone)
    try:
        S = dgnss.with_base(ROOT, trip, phone, P, S)
    except Exception as e:
        return dict(trip=trip, phone=phone, name=name, score=np.nan, h=np.zeros(0), err=repr(e)[:200])
    E = sdc.evaluate(P, tc.run_filter_tc(P, S, VARIANTS[name]))
    return dict(trip=trip, phone=phone, name=name, score=E["score_ekf"], h=E.get("h_ekf", np.zeros(0)), err="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))][::args.step]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(job, [(t, p, n) for n in VARIANTS for t, p in runs]))
    print(f"{len(runs)} turer, tid {time.time() - t0:.0f} s")
    df = pd.DataFrame([{k: v for k, v in x.items() if k != "h"} for x in res])
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_outlier.csv"), index=False)
    ok = set(map(tuple, df[df.err == ""].groupby(["trip", "phone"]).size().loc[lambda s: s == len(VARIANTS)].index))
    print(f"{len(ok)} turer med basedata i alle varianter")
    for n in VARIANTS:
        r = [x for x in res if x["name"] == n and (x["trip"], x["phone"]) in ok]
        s = np.array([x["score"] for x in r])
        h = np.concatenate([x["h"] for x in r])
        h = h[np.isfinite(h)]
        p50, p95 = np.percentile(h, 50), np.percentile(h, 95)
        print(f"{n:16s} samlet P50 {p50:.2f} P95 {p95:.2f} score {(p50 + p95) / 2:.2f} | snitt/tur {np.nanmean(s):.2f} "
              f"median/tur {np.nanmedian(s):.2f} verste {np.nanmax(s):.1f}", flush=True)


if __name__ == "__main__":
    main()
