"""
Kjor WLS, lost koblet og tett koblet NavEKF15 pa ALLE treningsturene med fasit (156), og
rapporter resultatet i tre grupper:

  tuning    de 71 turene alle innstillinger er valgt pa (turer_brukt_til_tuning.txt) - for optimistisk
  kontroll  de 85 turene filteret aldri har sett - det aerlige tallet
  alle      alle 156

    python sdc2023_ekf/score_all.py [--workers 8]

Forste gang ma turene som ikke er forbehandlet leses fra CSV (tar noen minutter per tur).
Resultat: score_all.csv (en rad per tur) og score_all_oppsummering.csv i denne mappen.
"""
import argparse
import glob
import os

# En traad per arbeidsprosess i matriseregningen (se sweep_tc.py). Ma settes for numpy importeres.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402
from pooled_score import GROUPS, PAPER  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
METHODS = ["WLS", "lost", "tett"]


def job(a):
    trip, phone = a
    try:
        P, S = tc.load_trip(ROOT, trip, phone)
        E0 = sdc.evaluate(P, sdc.run_filter(P))
        E1 = sdc.evaluate(P, tc.run_filter_tc(P, S))
        return trip, phone, E0["h_wls"], E0["h_ekf"], E1["h_ekf"], ""
    except Exception as e:  # en tur som feiler skal ikke stoppe hele kjoringen
        nan = np.array([np.nan])
        return trip, phone, nan, nan, nan, f"{type(e).__name__}: {e}"[:120]


def pooled(hs):
    h = np.concatenate(hs)
    h = h[np.isfinite(h)]
    if len(h) == 0:
        return np.nan, np.nan, np.nan
    p50, p95 = np.percentile(h, 50), np.percentile(h, 95)
    return p50, p95, (p50 + p95) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    runs = sorted(tuple(p.replace("\\", "/").split("/")[-3:-1]) for p in glob.glob(os.path.join(ROOT, "*", "*", "device_imu.csv")))
    tuned = set(open(os.path.join(HERE, "turer_brukt_til_tuning.txt")).read().split())
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(job, runs), 1):
            res.append(r)
            s = [sdc.gsdc_score(x) for x in r[2:5]]
            print(f"[{k}/{len(runs)}] {r[0]}/{r[1]}: WLS {s[0]:.2f}  lost {s[1]:.2f}  tett {s[2]:.2f} m  {r[5]}", flush=True)

    rows = []
    for trip, phone, hw, hl, ht, err in res:
        rows.append(dict(trip=trip, phone=phone, gruppe="tuning" if f"{trip}__{phone}" in tuned else "kontroll",
                         WLS=sdc.gsdc_score(hw), lost=sdc.gsdc_score(hl), tett=sdc.gsdc_score(ht), n=len(ht), feil=err))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "score_all.csv"), index=False)

    phone_group = {p: g for g, ps in GROUPS.items() for p in ps}
    df["telefongruppe"] = df["phone"].map(phone_group).fillna("Andre")
    by_id = {(r[0], r[1]): r for r in res}

    def summarize(sub, label):
        row = {"utvalg": label, "turer": len(sub), "feilet": int(sub["tett"].isna().sum())}
        for i, m in enumerate(METHODS):
            p50, p95, sc = pooled([by_id[(t, p)][2 + i] for t, p in zip(sub.trip, sub.phone)])
            row[f"{m} median/tur"] = sub[m].median()
            row[f"{m} snitt/tur"] = sub[m].clip(upper=50).mean()
            row[f"{m} samlet"] = sc
            row[f"{m} P50"], row[f"{m} P95"] = p50, p95
        return row

    out = [summarize(df[df.gruppe == "tuning"], "tuning (71)"), summarize(df[df.gruppe == "kontroll"], "kontroll (85)"), summarize(df, "alle (156)")]
    for g in list(GROUPS) + ["Andre"]:
        for grp in ("tuning", "kontroll"):
            sub = df[(df.telefongruppe == g) & (df.gruppe == grp)]
            if len(sub):
                out.append(summarize(sub, f"{g} - {grp}"))
    o = pd.DataFrame(out).set_index("utvalg").round(2)
    o.to_csv(os.path.join(HERE, "score_all_oppsummering.csv"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    print("\nScore regnet pa tre mater (snitt/tur er avkortet til 50 m per tur):")
    print(o[["turer", "feilet"] + [f"{m} {h}" for m in METHODS for h in ("median/tur", "snitt/tur", "samlet")]].to_string())
    print("\nAlle epoker slatt sammen: P50 og P95")
    print(o[[f"{m} {h}" for m in METHODS for h in ("P50", "P95")]].head(3).to_string())
    print(f"\nArtikkelen (136 turer, alle telefoner): P50 {PAPER['Alle'][0]}, P95 {PAPER['Alle'][1]}, score {sum(PAPER['Alle']) / 2:.2f}")
    bad = df[df.feil != ""]
    if len(bad):
        print("\nTurer som feilet:")
        print(bad[["trip", "phone", "feil"]].to_string(index=False))


if __name__ == "__main__":
    main()
