"""
Eksporter tre utvalgte turer til filer som kan lastes opp i ArcGIS Online / Experience Builder.
Hver tur kjores med alle stegene i metoden (WLS, lost koblet, tett koblet med fase, klokketilstander,
basestasjon, to runder), slik at kartet kan vise hva hvert steg gjor.

    python sdc2023_ekf/export_arcgis.py

Feltnavn og verdier er pa engelsk, siden webappen er pa engelsk. Resultat i sdc2023_ekf/arcgis_eksport/:
  routes_lines.geojson       en linje per rute og losning (ikke WLS, som er for hakkete til en linje)
  routes_points.csv          ett punkt per sekund per losning, med feil mot fasit (uten punkter over 50 m)
  routes_points.geojson      samme punkter som GeoJSON
  routes_points_small.geojson  bare WLS og ferdig losning - lettere kart
  routes_overview.csv        nokkeltall per rute og losning
  routes_info.csv            en rad per rute: fakta om turen og telefonens malinger, og forbedring i prosent
  routes_zoom_areas.geojson  rektangler rundt korte strekninger (30 s) der forskjellen mellom losningene
                             er lettest a se - til a zoome kartet rett dit
"""
import csv
import json
import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import dgnss  # noqa: E402
import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arcgis_eksport")
ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")

# (kategori, tur, telefon, telefonnavn, sted) - valgt etter score for den ferdige losningen blant de
# 156 treningsturene (kart/trips.js), alle i samme omrade (South Bay, innenfor ca. 20 km) og uten at
# rutene overlapper: nr. 3 av 156 (de to beste ligger andre steder), en som treffer snittet (1.46 m),
# og den fjerde darligste. Tre ulike telefoner.
ROUTES = [
    ("Best", "2023-05-19-20-10-us-ca-mtv-ie2", "sm-s908b", "Samsung Galaxy S22 Ultra", "Mountain View"),
    ("Average", "2021-08-24-20-32-us-ca-mtv-h", "pixel5", "Google Pixel 5", "Sunnyvale"),
    ("Poor", "2022-08-04-20-07-us-ca-sjc-q", "sm-a325f", "Samsung Galaxy A32", "San Jose"),
]
# (nokkel, steg, navn, tegnes som linje). Stegene folger tabellen i README.md.
SOLUTIONS = [
    ("ref", 0, "Ground truth", True),
    ("wls", 1, "1. Phone WLS", False),
    ("loose", 2, "2. EKF loosely coupled", True),
    ("phase", 3, "3. EKF tightly coupled with carrier phase", True),
    ("clock", 4, "4. + clock states", True),
    ("base", 5, "5. + base station", True),
    ("final", 6, "6. + two passes (final)", True),
]
# Parametere for de tett koblede stegene: (nokkel, med basestasjon, overstyring av DEFAULT_PARAMS_TC)
TIGHT = [
    ("phase", False, dict(isbStates=False, sharedPhaseClock=False, nPass=1)),
    ("clock", False, dict(nPass=1)),
    ("base", True, dict(nPass=1)),
    ("final", True, None),
]


def _latlon(deg):
    return [[round(float(la), 7), round(float(lo), 7)] for la, lo in deg[:, :2]]


def _err(h):
    return [None if not np.isfinite(v) else round(float(v), 2) for v in h]


def job(a):
    """Kjor alle stegene for en tur. Returnerer posisjon og feil per fasitpunkt for hver losning."""
    trip, phone = a
    P, S = tc.load_trip(ROOT, trip, phone)
    Sb = dgnss.with_base(ROOT, trip, phone, P, S, keep_uncorrected=True)
    E = sdc.evaluate(P, sdc.run_filter(P))
    d = dict(t=[round(float(v), 1) for v in E["tg"]],
             ref=_latlon(E["ref_deg"]), wls=_latlon(E["wls_deg"]), loose=_latlon(E["ekf_deg"]),
             e_ref=[0.0] * len(E["tg"]), e_wls=_err(E["h_wls"]), e_loose=_err(E["h_ekf"]))
    for key, use_base, params in TIGHT:
        Ek = sdc.evaluate(P, tc.run_filter_tc(P, Sb if use_base else S, params))
        d[key], d["e_" + key] = _latlon(Ek["ekf_deg"]), _err(Ek["h_ekf"])
    d["info"] = route_info(P, S, E, float(np.isfinite(dgnss.trip_correction(ROOT, trip, phone, P, S)).mean()))
    return d


MODERN_SIGNALS = ("GPS_L5_Q", "GAL_E5A_Q", "QZS_L5_Q", "BDS_B2A_P")  # det andre frekvensbandet (L5/E5a), mer noyaktig enn L1


def route_info(P, S, E, base_cover):
    """Fakta om turen og om malingene telefonen gir - det som forklarer hvorfor rutene kommer ulikt ut."""
    tg = E["tg"]
    speed = np.hypot(E["v_ref"][:, 0], E["v_ref"][:, 1])  # fasitens fart [m/s]
    dt = np.diff(tg, prepend=tg[0])
    ok = np.isfinite(S["prc"]) & (S["cn0"] >= 20.0) & (S["el"] >= 10.0)  # samme krav som filteret bruker
    ep = np.repeat(np.arange(len(S["ep_start"]) - 1), np.diff(S["ep_start"]))
    n_ep = len(S["ep_start"]) - 1
    names = [str(x) for x in S["sig_names"]]
    modern = np.isin(S["sig"], [i for i, x in enumerate(names) if x in MODERN_SIGNALS])
    sat = S["sat_id"] % 100000  # sat_id er signaltype * 100000 + konstellasjon * 1000 + satellittnummer
    n_sat = [len(np.unique(sat[a:b][ok[a:b]])) for a, b in zip(S["ep_start"][:-1], S["ep_start"][1:])]
    return dict(duration_min=round(float(tg[-1] - tg[0]) / 60.0, 1),
                distance_km=round(float(np.sum(speed * dt)) / 1000.0, 1),
                mean_speed_kmh=round(float(np.mean(speed)) * 3.6, 1),
                max_speed_kmh=round(float(np.max(speed)) * 3.6, 1),
                stopped_pct=round(100.0 * float(np.mean(speed < 0.5)), 1),
                satellites_per_second=round(float(np.mean(n_sat)), 1),
                measurements_per_second=round(float(ok.sum()) / n_ep, 1),
                signal_types=", ".join(sorted(names)),
                dual_frequency="Yes" if (ok & modern).any() else "No",
                modern_signal_pct=round(100.0 * float((ok & modern).sum()) / float(ok.sum()), 1),
                carrier_phase_pct=round(100.0 * float((ok & S["ph_ok"]).sum()) / float(ok.sum()), 1),
                mean_signal_strength_dbhz=round(float(np.mean(S["cn0"][ok])), 1),
                base_station_pct=round(100.0 * base_cover, 1))


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    k = (len(v) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


MAX_ERR_M = 50.0  # punkter lenger unna fasit enn dette tas ikke med i punktlaget (grove WLS-utbrudd, opptil
                  # flere km, som ellers trekker kartutsnittet ut). Nokkeltallene regnes fortsatt av alle punkter.
POINT_STEPS_SMALL = (1, 6)  # stegene som er med i det lille punktlaget: WLS (har ingen linje) og ferdig losning
WIN_S = 30      # lengden pa et utsnitt [s]
MIN_GAP_S = 90  # minste avstand i tid mellom to utsnitt pa samme rute
PAD_M = 25.0    # luft rundt utsnittet [m]


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def hotspots(d, cat, trip, phone):
    """Finn korte utsnitt (30 s) der forskjellen mellom losningene er lettest a se:
    storst forbedring fra WLS til ferdig losning, storst WLS-feil, og der den ferdige losningen sliter mest.
    Returnerer rektangler (GeoJSON-polygoner) som kartet kan zoome til."""
    t, n = d["t"], len(d["t"])
    lat, lon = [p[0] for p in d["ref"]], [p[1] for p in d["ref"]]
    cand = []
    for i in range(0, n - WIN_S, 5):
        j = i + WIN_S
        ew, el, ef = _mean(d["e_wls"][i:j]), _mean(d["e_loose"][i:j]), _mean(d["e_final"][i:j])
        if None in (ew, el, ef):
            continue
        # bilen ma bevege seg, ellers er det ingenting a se (minst ~100 m i utsnittet)
        dist = math.hypot((lat[j] - lat[i]) * 111320.0, (lon[j] - lon[i]) * 111320.0 * math.cos(math.radians(lat[i])))
        if dist < 100.0:
            continue
        cand.append(dict(i=i, j=j, wls=ew, loose=el, final=ef))
    picks = []

    def pick(key, label, count):
        for c in sorted(cand, key=key, reverse=True):
            if len([p for p in picks if p["type"] == label]) >= count:
                break
            if all(abs(t[c["i"]] - t[p["i"]]) >= MIN_GAP_S for p in picks):
                picks.append(dict(c, type=label))

    pick(lambda c: c["wls"] - c["final"], "Largest improvement from WLS to final", 2)
    pick(lambda c: c["wls"], "Largest WLS error", 1)
    pick(lambda c: c["final"], "Where the final solution struggles most", 1)
    feats = []
    for k, c in enumerate(sorted(picks, key=lambda c: c["i"]), 1):
        la, lo = lat[c["i"]:c["j"]], lon[c["i"]:c["j"]]
        dlat = PAD_M / 111320.0
        dlon = PAD_M / (111320.0 * math.cos(math.radians(la[0])))
        s, n_, w, e = min(la) - dlat, max(la) + dlat, min(lo) - dlon, max(lo) + dlon
        feats.append({"type": "Feature",
                      "properties": dict(category=cat, route=trip, phone=phone, zoom_area=f"{cat} {k}", type=c["type"],
                                         time_from_s=t[c["i"]], time_to_s=t[c["j"]],
                                         wls_error_m=round(c["wls"], 2), loose_error_m=round(c["loose"], 2),
                                         final_error_m=round(c["final"], 2), improvement_m=round(c["wls"] - c["final"], 2)),
                      "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n_], [w, n_], [w, s]]]}})
    return feats


def main():
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(len(ROUTES)) as ex:
        data = list(ex.map(job, [(r[1], r[2]) for r in ROUTES]))
    lines, points, rows, overview, spots, info = [], [], [], [], [], []
    ranks = {}
    trips_js = os.path.join(HERE, "kart", "trips.js")  # plassering blant alle treningsturene (make_map_viewer.py)
    if os.path.exists(trips_js):
        allt = json.loads(open(trips_js, encoding="utf-8").read()[len("window.TRIPS = "):-1])
        allt.sort(key=lambda x: x["tight"][2])
        ranks = {(x["trip"], x["phone"]): (k, len(allt)) for k, x in enumerate(allt, 1)}
    for (cat, trip, phone, phone_name, place), d in zip(ROUTES, data):
        n = len(d["t"])
        spots += hotspots(d, cat, trip, phone)
        for key, step, name, as_line in SOLUTIONS:
            pos, err = d[key], d["e_" + key]
            p50 = round(pct(err, 50), 2)
            p95 = round(pct(err, 95), 2)
            score = round((pct(err, 50) + pct(err, 95)) / 2, 2)
            common = dict(category=cat, route=trip, phone=phone, phone_name=phone_name, place=place, solution=name, step=step)
            overview.append(dict(common, p50_m=p50, p95_m=p95, score_m=score, max_m=round(max(x for x in err if x is not None), 2),
                                 duration_s=round(d["t"][-1] - d["t"][0]), points=n))
            if as_line:
                lines.append({"type": "Feature", "properties": dict(common, p50_m=p50, p95_m=p95, score_m=score),
                              "geometry": {"type": "LineString", "coordinates": [[lo, la] for la, lo in pos]}})
            for i in range(n):
                if err[i] is None or err[i] > MAX_ERR_M:
                    continue
                row = dict(common, time_s=d["t"][i], error_m=err[i], latitude=pos[i][0], longitude=pos[i][1])
                rows.append(row)
                points.append({"type": "Feature", "properties": {k: v for k, v in row.items() if k not in ("latitude", "longitude")},
                               "geometry": {"type": "Point", "coordinates": [pos[i][1], pos[i][0]]}})

        sc = {o["step"]: o["score_m"] for o in overview if o["category"] == cat and o["step"]}
        best = min(sc, key=sc.get)
        rank, n_all = ranks.get((trip, phone), ("", ""))
        info.append(dict(category=cat, route=trip, date=trip[:10], phone=phone, phone_name=phone_name, place=place,
                         rank=rank, routes_total=n_all, **d["info"],
                         wls_score_m=sc[1], loose_score_m=sc[2], final_score_m=sc[6],
                         improvement_pct=round(100.0 * (1.0 - sc[6] / sc[1])),
                         best_step=next(n for _, st, n, _ in SOLUTIONS if st == best), best_score_m=sc[best],
                         best_improvement_pct=round(100.0 * (1.0 - sc[best] / sc[1]))))

    def write_geojson(name, feats):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f, separators=(",", ":"))

    def write_csv(name, data_rows):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
            w.writeheader()
            w.writerows(data_rows)

    write_geojson("routes_lines.geojson", lines)
    write_geojson("routes_points.geojson", points)
    write_geojson("routes_points_small.geojson", [f for f in points if f["properties"]["step"] in POINT_STEPS_SMALL])
    write_csv("routes_points.csv", rows)
    write_csv("routes_overview.csv", overview)
    write_csv("routes_info.csv", info)
    write_geojson("routes_zoom_areas.geojson", spots)
    print(f"{len(spots)} utsnitt:")
    for f in spots:
        q = f["properties"]
        print(f"  {q['zoom_area']:10s} {q['type']:40s} t={q['time_from_s']:6.0f} s  WLS {q['wls_error_m']:5.1f}  lost {q['loose_error_m']:5.1f}  ferdig {q['final_error_m']:5.1f} m")
    print(f"Eksportert til {OUT}: {len(lines)} linjer, {len(rows)} punkter")
    for o in overview:
        if o["step"]:
            print(f"  {o['category']:8s} {o['phone']:9s} {o['solution']:42s} P50 {o['p50_m']:5.2f}  P95 {o['p95_m']:5.2f}  score {o['score_m']:5.2f} m")


if __name__ == "__main__":
    main()
