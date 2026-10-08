"""
Sammenlign parametersett for NavEKF15 pa alle cachede SDC2023-turer (sdc2023_cache/).

    python sdc2023_ekf/sweep_ekf_params.py [--tmax 600] [--workers 11]     (--tmax 0 = hele turen)

Rediger VARIANTS under for a teste andre sett. Skriver median/snitt av GSDC-score per variant
og per telefonmodell.
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import sdc2023 as sdc

VARIANTS = {
    "standard": {},
    "v0.15": dict(vNoiseSigma_NE_mps=0.15, vNoiseSigma_D_mps=0.25),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(sdc.REPO, "sdc2023_cache"))
    ap.add_argument("--tmax", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.cache, "*.npz")))
    phones = [os.path.basename(p)[:-4].split("__")[1] for p in paths]
    tmax = args.tmax if args.tmax > 0 else None
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for name, params in VARIANTS.items():
            r = list(ex.map(sdc.trip_score, [(p, params, tmax) for p in paths]))
            res[name] = np.array([x[0] for x in r])
            wls = np.array([x[1] for x in r])
            print(f"{name:12s} median {np.nanmedian(res[name]):.2f}  snitt {np.nanmean(np.minimum(res[name], 15)):.2f}  "
                  f"bedre enn standard pa {(res[name] < res['standard'] - 1e-9).sum():2d}/{len(paths)}  verste {np.nanmax(res[name]):.1f}", flush=True)
    print(f"{'WLS':12s} median {np.nanmedian(wls):.2f}  snitt {np.nanmean(np.minimum(wls, 15)):.2f}")
    df = pd.DataFrame(res)
    df["phone"] = phones
    df["WLS"] = wls
    pd.set_option("display.width", 250)
    print("\nMedian per telefon:")
    print(df.groupby("phone").median().round(2).assign(n=df.groupby("phone").size()).to_string())
    df.insert(0, "trip", [os.path.basename(p)[:-4] for p in paths])
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_ekf_params.csv"), index=False)


if __name__ == "__main__":
    main()
