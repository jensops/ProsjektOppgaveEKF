"""
Sammenlign innstillinger for tett koblet NavEKF15 pa alle cachede turer, mot dagens
lost koblede filter og WLS.

    python sdc2023_ekf/sweep_tc.py [--tmax 600] [--workers 11]      (--tmax 0 = hele turen)

Rediger VARIANTS under. Forste gang leses satellittmalingene fra device_gnss.csv for
hver tur (lagres i sdc2023_cache_tc/), det tar noen minutter.
"""
import argparse
import glob
import os

# En traad per arbeidsprosess i matriseregningen. Uten dette bruker hver prosess flere kjerner
# hver (numpy/BLAS), og med mange prosesser samtidig kjemper de om de samme kjernene - kjoringen
# gar da mange ganger tregere. Ma settes for numpy importeres.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np
import pandas as pd

import sdc2023 as sdc
import sdc2023_tc as tc

ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")

VARIANTS = {
    "tc": {},
}


def job(a):
    trip, phone, params, tmax = a
    P, S = tc.load_trip(ROOT, trip, phone)
    if params is None:  # lost koblet referanse
        E = sdc.evaluate(P, sdc.run_filter(P, None, tmax), tmax)
        return E["score_ekf"], E["score_wls"], 0.0
    est = tc.run_filter_tc(P, S, params, tmax)
    E = sdc.evaluate(P, est, tmax)
    return E["score_ekf"], E["score_wls"], est["n_down"] / max(est["n_meas"], 1)


def main(variants=None):
    variants = variants or VARIANTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--phones", default=None, help="kommaseparert, f.eks. mi8,pixel5")
    args = ap.parse_args()
    tmax = args.tmax if args.tmax > 0 else None
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))]
    if args.phones:
        runs = [r for r in runs if r[1] in args.phones.split(",")]
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        r = list(ex.map(job, [(t, p, None, tmax) for t, p in runs]))
        res["lost"] = np.array([x[0] for x in r])
        wls = np.array([x[1] for x in r])
        print(f"{len(runs)} turer. WLS median {np.nanmedian(wls):.2f} | lost koblet median {np.nanmedian(res['lost']):.2f}  snitt {np.nanmean(np.minimum(res['lost'], 15)):.2f}", flush=True)
        for name, params in variants.items():
            r = list(ex.map(job, [(t, p, params, tmax) for t, p in runs]))
            s = np.array([x[0] for x in r])
            res[name] = s
            print(f"{name:22s} median {np.nanmedian(s):.2f}  snitt {np.nanmean(np.minimum(np.nan_to_num(s, nan=15), 15)):.2f}  "
                  f"bedre enn lost pa {(s < res['lost'] - 1e-9).sum():2d}/{len(runs)}  verste {np.nanmax(s):5.1f}  "
                  f"nedvektet {100 * np.mean([x[2] for x in r]):.1f} %", flush=True)
    df = pd.DataFrame(res)
    df.insert(0, "WLS", wls)
    df["phone"] = [p for _, p in runs]
    pd.set_option("display.width", 250)
    print("\nMedian per telefon:")
    print(df.groupby("phone").median().round(2).assign(n=df.groupby("phone").size()).to_string())
    df.insert(0, "trip", [t for t, _ in runs])
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_tc.csv"), index=False)


if __name__ == "__main__":
    main()
