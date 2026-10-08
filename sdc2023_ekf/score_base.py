"""
Tett koblet filter med og uten basestasjonskorreksjon (dgnss.py), alle cachede treningsturer.

    python sdc2023_ekf/score_base.py [--tmax 0] [--workers 11] [--step 1]

Basedata lastes ned fra NOAA CORS forste gang (ca. 1.4 MB per dogn, lagres i basestasjon/).
Resultat: score_base.csv (en rad per tur og variant).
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
VARIANTS = ["uten base", "base", "base, behold ukorrigerte"]


def job(a):
    trip, phone, name, tmax = a
    P, S = tc.load_trip(ROOT, trip, phone)
    cover = np.nan
    if name != "uten base":
        try:
            S = dgnss.with_base(ROOT, trip, phone, P, S, keep_uncorrected=name.endswith("ukorrigerte"))
            cover = float(np.isfinite(dgnss.trip_correction(ROOT, trip, phone, P, S)).mean())
        except Exception as e:  # manglende basedata e.l. - turen kjores da uten korreksjon
            return dict(trip=trip, phone=phone, name=name, score=np.nan, h=np.zeros(0), cover=0.0, err=repr(e)[:200])
    E = sdc.evaluate(P, tc.run_filter_tc(P, S, None, tmax), tmax)
    e = E.get("err_ekf", np.full((3, 1), np.nan))
    return dict(trip=trip, phone=phone, name=name, score=E["score_ekf"], h=E.get("h_ekf", np.zeros(0)), cover=cover,
                bias_n=np.nanmean(e[0]), bias_e=np.nanmean(e[1]), bias_d=np.nanmean(e[2]), err="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--step", type=int, default=1)
    args = ap.parse_args()
    tmax = args.tmax if args.tmax > 0 else None
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))][::args.step]

    # Hent basedata en tur av gangen forst, sa ikke flere prosesser laster ned samme fil samtidig
    done = set()
    for trip, phone in runs:
        if trip in done:
            continue
        done.add(trip)
        P = sdc.load_cached(os.path.join(sdc.REPO, "sdc2023_cache", f"{trip}__{phone}.npz"))
        stn = dgnss.station_for(np.degrees(np.nanmedian(P["r_wls_rad"][:, 0])))
        t_ms = pd.read_csv(os.path.join(ROOT, trip, phone, "device_gnss.csv"), usecols=["utcTimeMillis"])["utcTimeMillis"]
        t0 = t_ms.iloc[0] / 1000.0
        try:
            n = len(dgnss.base_for_span(stn, t0, t_ms.iloc[-1] / 1000.0))
            print(f"basedata {trip:45s} {stn}  {n} pseudoavstander", flush=True)
        except Exception as e:
            print(f"basedata {trip:45s} {stn}  FEIL: {e!r}", flush=True)

    t_start = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(job, [(t, p, n, tmax) for n in VARIANTS for t, p in runs]))
    print(f"tid {time.time() - t_start:.0f} s")
    df = pd.DataFrame([{k: v for k, v in x.items() if k != "h"} for x in res])
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_base.csv"), index=False)
    bad = df[df["err"] != ""]
    if len(bad):
        print(f"{bad['trip'].nunique()} turer uten basekorreksjon:", sorted(bad["trip"].unique())[:10], bad["err"].iloc[0])
    okruns = set(zip(df[df.name == "base"].dropna(subset=["score"]).trip, df[df.name == "base"].dropna(subset=["score"]).phone))
    print(f"\n{len(okruns)} av {len(runs)} turer har basekorreksjon. Tallene under gjelder disse.")
    for n in VARIANTS:
        r = [x for x in res if x["name"] == n and (x["trip"], x["phone"]) in okruns]
        s = np.array([x["score"] for x in r])
        h = np.concatenate([x["h"] for x in r])
        h = h[np.isfinite(h)]
        print(f"{n:26s} samlet P50 {np.percentile(h, 50):.2f} P95 {np.percentile(h, 95):.2f} score {(np.percentile(h, 50) + np.percentile(h, 95)) / 2:.2f}"
              f" | snitt/tur {np.nanmean(s):.2f} median/tur {np.nanmedian(s):.2f} verste {np.nanmax(s):.1f}", flush=True)
    pv = df.pivot_table(index="phone", columns="name", values="score", aggfunc="median")[VARIANTS]
    pv["n"] = df[df.name == VARIANTS[0]].groupby("phone").size()
    pd.set_option("display.width", 250)
    print(pv.round(2).to_string())
    p2 = df.pivot_table(index=["trip", "phone"], columns="name", values="score")
    x = p2["base"] - p2["uten base"]
    print(f"\nbase bedre pa {(x < 0).sum()} turer, verre pa {(x > 0).sum()}; verre med > 0.3 m: {(x > 0.3).sum()}; bedre med > 0.3 m: {(x < -0.3).sum()}")
    b = df[df.name == "base"]
    print(f"dekning (andel malinger med korreksjon): median {b.cover.median():.2f}, laveste {b.cover.min():.2f}")


if __name__ == "__main__":
    main()
