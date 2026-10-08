"""
Samme resultater regnet pa tre mater, for a se hva regnematen betyr:

  median per tur : en score per tur, sa medianen av dem (slik vi har rapportert til na)
  snitt per tur  : en score per tur, sa gjennomsnittet (slik Kaggle-konkurransen gjor)
  samlet         : feilene fra alle epoker i alle turer slas sammen, og P50/P95 tas av
                   hele mengden (slik Motooka, NAVIGATION 2026, lign. 41 / tabell 2-3 leses)

Sammenligner WLS, lost koblet og tett koblet NavEKF15 pa alle cachede turer (hele turen).
Evalueringsvinduet er som ellers hos oss: fra 10 s etter at bilen forste gang kjorer -
artikkelen evaluerer hele turen, sa tallene er fortsatt ikke helt like i grunnlaget.

    python sdc2023_ekf/pooled_score.py [--workers 11]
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

# Samme inndeling som i artikkelens figur 7
GROUPS = {
    "Pixel 4/4XL/5": ["pixel4", "pixel4xl", "pixel5"],
    "Pixel 6 Pro": ["pixel6pro"],
    "Pixel 7 Pro": ["pixel7pro"],
    "Xiaomi Mi 8": ["mi8"],
    "Samsung S": ["sm-g988b", "sm-s908b", "samsungs22ultra", "samsungs21ultra"],
    "Samsung A": ["sm-a217m", "sm-a226b", "sm-a205u", "sm-a325f", "sm-a505g", "sm-a600t", "samsunga325g", "samsunga32"],
}
# Artikkelens tabell 2 og 3, raden "DGNSS/INS with time-adj. and AEKF": (P50, P95)
PAPER = {"Pixel 4/4XL/5": (0.47, 1.12), "Pixel 6 Pro": (0.66, 1.82), "Pixel 7 Pro": (0.49, 1.06),
         "Xiaomi Mi 8": (0.61, 1.25), "Samsung S": (0.66, 1.39), "Samsung A": (1.21, 3.91), "Alle": (0.54, 1.30)}
METHODS = [("WLS", 1), ("lost", 2), ("tett", 3)]


def job(a):
    trip, phone = a
    P, S = tc.load_trip(ROOT, trip, phone)
    E0 = sdc.evaluate(P, sdc.run_filter(P))
    E1 = sdc.evaluate(P, tc.run_filter_tc(P, S))
    return phone, E0["h_wls"], E0["h_ekf"], E1["h_ekf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(job, runs))

    groups = dict(GROUPS)
    groups["Alle"] = sorted({r[0] for r in res})
    rows = []
    for name, phones in groups.items():
        sel = [r for r in res if r[0] in phones]
        if not sel:
            continue
        row = {"gruppe": name, "turer": len(sel)}
        for label, k in METHODS:
            per_trip = np.array([sdc.gsdc_score(r[k]) for r in sel])
            h = np.concatenate([r[k] for r in sel])
            h = h[np.isfinite(h)]
            p50, p95 = np.percentile(h, 50), np.percentile(h, 95)
            row[f"{label} median/tur"] = np.nanmedian(per_trip)
            row[f"{label} snitt/tur"] = np.nanmean(per_trip)
            row[f"{label} samlet"] = (p50 + p95) / 2
            row[f"{label} samlet P50"] = p50
            row[f"{label} samlet P95"] = p95
        if name in PAPER:
            row["artikkel P50"], row["artikkel P95"] = PAPER[name]
            row["artikkel score"] = sum(PAPER[name]) / 2
        rows.append(row)
    df = pd.DataFrame(rows).set_index("gruppe").round(2)
    pd.set_option("display.width", 250)
    print(f"{len(res)} turer, hele turen. Score i meter.\n")
    print("Score regnet pa tre mater:")
    print(df[["turer"] + [f"{m} {how}" for m, _ in METHODS for how in ("median/tur", "snitt/tur", "samlet")]].to_string())
    print("\nSamlet (alle epoker slatt sammen): P50 og P95, med artikkelens tall:")
    print(df[[f"{m} samlet {p}" for m, _ in METHODS for p in ("P50", "P95")] + ["artikkel P50", "artikkel P95", "artikkel score"]].to_string())
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pooled_score.csv"))


if __name__ == "__main__":
    main()
