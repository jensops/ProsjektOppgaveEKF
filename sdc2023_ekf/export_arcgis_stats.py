"""
Statistikk til siden "View Statistics" i webappen (ArcGIS Experience Builder): Kaggle-resultatene
steg for steg, og fordelingen av feil over alle treningsturene. Leser kart/trips.js og kart/data/, som
make_map_viewer.py lager, sa det tar bare et sekund.

    python sdc2023_ekf/export_arcgis_stats.py

Feltnavn og verdier er pa engelsk, siden webappen er pa engelsk. Resultat i sdc2023_ekf/arcgis_eksport/:
  stats_kaggle.csv    Kaggle-score (privat og offentlig) for hvert steg, og vinnerne som referanse
  stats_trips.csv     en rad per treningstur: score for WLS, lost koblet og ferdig losning
  stats_summary.csv   snitt, median, standardavvik osv. per losning over alle turene
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arcgis_eksport")

# Sene innsendinger til GSDC 2023 (40 testturer), se README.md. (steg, navn, type, privat, offentlig)
KAGGLE = [
    (1, "1. Phone WLS", "Baseline", 4.862, 4.013),
    (2, "2. EKF tightly coupled with carrier phase", "Kalman filter", 3.600, 2.889),
    (3, "3. + clock states", "Kalman filter", 3.132, 2.605),
    (4, "4. + base station", "Measurement correction", 2.406, 1.841),
    (5, "5. + corrected carrier-phase sign", "Measurement correction", 2.372, 1.841),
    (6, "6. + two passes (final)", "Screening", 1.797, 1.748),
]
# Vinnerne av konkurransen (privat score). Offentlig score er ikke notert.
WINNERS = [("Competition winner (Motooka)", 0.883), ("Second place (Suzuki)", 0.928)]

# Turer der telefonens WLS har grove utbrudd (opptil flere hundre km) gir en WLS-score som odelegger
# snitt og standardavvik. Over denne grensen tas WLS og lost koblet ikke med for turen (feltene star tomme).
WLS_OUTLIER_M = 20.0


def brand(phone):
    return "Google" if phone.startswith("pixel") else "Xiaomi" if phone.startswith("mi") else "Samsung"


def area(trip_id):
    """Omrade fra breddegraden til forste fasitpunkt (kart/data/): sor for 36 grader er Los Angeles."""
    txt = open(os.path.join(HERE, "kart", "data", trip_id + ".js"), encoding="utf-8").read()
    lat = float(txt.split('"ref":[', 1)[1].split(",", 1)[0])
    return "Los Angeles" if lat < 36.0 else "San Francisco Bay Area"


def main():
    os.makedirs(OUT, exist_ok=True)
    trips = json.loads(open(os.path.join(HERE, "kart", "trips.js"), encoding="utf-8").read()[len("window.TRIPS = "):-1])
    trips.sort(key=lambda x: x["tight"][2])

    def write_csv(name, rows):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # --- Kaggle ---
    wls_priv, wls_pub = KAGGLE[0][3], KAGGLE[0][4]
    rows = [dict(step=st, solution=name, type=typ, private_m=priv, public_m=pub,
                 private_improvement_pct=round(100.0 * (1.0 - priv / wls_priv)),
                 public_improvement_pct=round(100.0 * (1.0 - pub / wls_pub)))
            for st, name, typ, priv, pub in KAGGLE]
    rows += [dict(step=7 + k, solution=name, type="Reference", private_m=priv, public_m="",
                  private_improvement_pct=round(100.0 * (1.0 - priv / wls_priv)), public_improvement_pct="")
             for k, (name, priv) in enumerate(WINNERS)]
    write_csv("stats_kaggle.csv", rows)

    # --- en rad per tur ---
    rows = []
    for rank, x in enumerate(trips, 1):
        wls, loose, final = x["wls"][2], x["loose"][2], x["tight"][2]
        bad = wls > WLS_OUTLIER_M
        rows.append(dict(rank=rank, route=x["trip"], date=x["trip"][:10], year=int(x["trip"][:4]), phone=x["phone"], brand=brand(x["phone"]),
                         area=area(x["id"]),
                         duration_min=round(x["n"] / 60.0, 1),
                         wls_score_m="" if bad else wls, loose_score_m="" if bad else loose, final_score_m=final,
                         final_p50_m=x["tight"][0], final_p95_m=x["tight"][1],
                         improvement_pct="" if bad else round(100.0 * (1.0 - final / wls)),
                         wls_outlier="Yes" if bad else "No", base_station="Yes" if x.get("base", True) else "No"))
    write_csv("stats_trips.csv", rows)

    # --- oppsummering per losning ---
    def summary(name, step, v):
        v = np.array([y for y in v if y != ""], dtype=float)
        return dict(step=step, solution=name, routes=len(v), mean_m=round(float(v.mean()), 2), median_m=round(float(np.median(v)), 2),
                    std_m=round(float(v.std(ddof=1)), 2), min_m=round(float(v.min()), 2),
                    p25_m=round(float(np.percentile(v, 25)), 2), p75_m=round(float(np.percentile(v, 75)), 2),
                    p90_m=round(float(np.percentile(v, 90)), 2), max_m=round(float(v.max()), 2),
                    under_1m_pct=round(100.0 * float((v < 1.0).mean())), under_2m_pct=round(100.0 * float((v < 2.0).mean())))

    summ = [summary("1. Phone WLS", 1, [r["wls_score_m"] for r in rows]),
            summary("2. EKF loosely coupled", 2, [r["loose_score_m"] for r in rows]),
            summary("3. Final solution", 3, [r["final_score_m"] for r in rows])]
    write_csv("stats_summary.csv", summ)

    n_bad = sum(r["wls_outlier"] == "Yes" for r in rows)
    print(f"{len(rows)} turer, {n_bad} med WLS-score over {WLS_OUTLIER_M:.0f} m (WLS og lost koblet tatt ut for dem)")
    for s in summ:
        print(f"  {s['solution']:24s} n={s['routes']:3d}  snitt {s['mean_m']:5.2f}  median {s['median_m']:5.2f}  std {s['std_m']:5.2f}"
              f"  min {s['min_m']:5.2f}  maks {s['max_m']:5.2f}  under 1 m: {s['under_1m_pct']} %  under 2 m: {s['under_2m_pct']} %")
    by = {}
    for r in rows:
        by.setdefault(r["brand"], []).append(r["final_score_m"])
    for b, v in sorted(by.items()):
        print(f"  {b:8s} {len(v):3d} turer, ferdig losning snitt {np.mean(v):.2f} m, median {np.median(v):.2f} m")


if __name__ == "__main__":
    main()
