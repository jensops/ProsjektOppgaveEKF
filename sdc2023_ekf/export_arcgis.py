"""
Eksporter utvalgte turer til filer som kan lastes opp i ArcGIS Online / Experience Builder.
Leser dataene kartviseren allerede har laget (kart/data/, se make_map_viewer.py).

    python sdc2023_ekf/export_arcgis.py

Resultat i sdc2023_ekf/arcgis_eksport/:
  ruter_linjer.geojson   en linje per rute og losning (fasit, lost koblet, tett koblet)
  ruter_punkter.csv      ett punkt per sekund per losning, med feil mot fasit
  ruter_punkter.geojson  samme punkter som GeoJSON
  ruter_oversikt.csv     nokkeltall per rute og losning
  ruter_utsnitt.geojson  rektangler rundt korte strekninger (30 s) der forskjellen mellom losningene
                         er lettest a se - til a zoome kartet rett dit
"""
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "kart", "data")
OUT = os.path.join(HERE, "arcgis_eksport")

# (kategori, tur, telefon) - valgt etter score for det tett koblede filteret blant de 71 turene
ROUTES = [
    ("Beste", "2020-08-13-21-41-us-ca-mtv-sf-280", "pixel4"),
    ("Gjennomsnittlig", "2021-03-16-20-40-us-ca-mtv-b", "pixel4xl"),
    ("Darlig", "2022-02-24-18-29-us-ca-lax-o", "pixel5"),
]
# (nokkel i dataene, navn, feil-nokkel, tegnes som linje)
SOLUTIONS = [
    ("ref", "Fasit", None, True),
    ("wls", "WLS", "e_wls", False),
    ("loose", "EKF lost koblet", "e_loose", True),
    ("tight", "EKF tett koblet med fase", "e_tight", True),
]


def load(trip, phone):
    txt = open(os.path.join(SRC, f"{trip}__{phone}.js"), encoding="utf-8").read()
    return json.loads(txt[len("window.tripLoaded("):-2])


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    k = (len(v) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


WIN_S = 30      # lengden pa et utsnitt [s]
MIN_GAP_S = 90  # minste avstand i tid mellom to utsnitt pa samme rute
PAD_M = 25.0    # luft rundt utsnittet [m]


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def hotspots(d, cat):
    """Finn korte utsnitt (30 s) der forskjellen mellom losningene er lettest a se:
    storst forbedring fra lost til tett koblet, storst WLS-feil, og der tett koblet sliter mest.
    Returnerer rektangler (GeoJSON-polygoner) som kartet kan zoome til."""
    t, n = d["t"], len(d["t"])
    lat, lon = d["ref"][0::2], d["ref"][1::2]
    cand = []
    for i in range(0, n - WIN_S, 5):
        j = i + WIN_S
        ew, el, et = _mean(d["e_wls"][i:j]), _mean(d["e_loose"][i:j]), _mean(d["e_tight"][i:j])
        if None in (ew, el, et):
            continue
        # bilen ma bevege seg, ellers er det ingenting a se (minst ~100 m i utsnittet)
        dist = math.hypot((lat[j] - lat[i]) * 111320.0, (lon[j] - lon[i]) * 111320.0 * math.cos(math.radians(lat[i])))
        if dist < 100.0:
            continue
        cand.append(dict(i=i, j=j, wls=ew, lost=el, tett=et))
    picks = []

    def pick(key, label, count):
        for c in sorted(cand, key=key, reverse=True):
            if len([p for p in picks if p["type"] == label]) >= count:
                break
            if all(abs(t[c["i"]] - t[p["i"]]) >= MIN_GAP_S for p in picks):
                picks.append(dict(c, type=label))

    pick(lambda c: c["lost"] - c["tett"], "Storst forbedring fra lost til tett koblet", 2)
    pick(lambda c: c["wls"], "Storst WLS-feil", 1)
    pick(lambda c: c["tett"], "Der tett koblet filter sliter mest", 1)
    feats = []
    for k, c in enumerate(sorted(picks, key=lambda c: c["i"]), 1):
        la, lo = lat[c["i"]:c["j"]], lon[c["i"]:c["j"]]
        dlat = PAD_M / 111320.0
        dlon = PAD_M / (111320.0 * math.cos(math.radians(la[0])))
        s, n_, w, e = min(la) - dlat, max(la) + dlat, min(lo) - dlon, max(lo) + dlon
        feats.append({"type": "Feature",
                      "properties": dict(kategori=cat, rute=d["trip"], telefon=d["phone"], utsnitt=f"{cat} {k}", type=c["type"],
                                         tid_fra_s=t[c["i"]], tid_til_s=t[c["j"]],
                                         wls_feil_m=round(c["wls"], 2), lost_feil_m=round(c["lost"], 2), tett_feil_m=round(c["tett"], 2),
                                         forbedring_m=round(c["lost"] - c["tett"], 2)),
                      "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n_], [w, n_], [w, s]]]}})
    return feats


def main():
    os.makedirs(OUT, exist_ok=True)
    lines, points, rows, overview, spots = [], [], [], [], []
    for cat, trip, phone in ROUTES:
        d = load(trip, phone)
        n = len(d["t"])
        spots += hotspots(d, cat)
        for key, name, ekey, as_line in SOLUTIONS:
            lat, lon = d[key][0::2], d[key][1::2]
            err = d[ekey] if ekey else [0.0] * n
            p50 = round(pct(err, 50), 2) if ekey else 0.0
            p95 = round(pct(err, 95), 2) if ekey else 0.0
            score = round((p50 + p95) / 2, 2)
            common = dict(kategori=cat, rute=trip, telefon=phone, losning=name)
            overview.append(dict(common, p50_m=p50, p95_m=p95, score_m=score, antall_punkter=n))
            if as_line:
                lines.append({"type": "Feature", "properties": dict(common, p50_m=p50, p95_m=p95, score_m=score),
                              "geometry": {"type": "LineString", "coordinates": [[lo, la] for la, lo in zip(lat, lon)]}})
            for i in range(n):
                if err[i] is None:
                    continue
                row = dict(common, tid_s=d["t"][i], feil_m=err[i], latitude=lat[i], longitude=lon[i])
                rows.append(row)
                points.append({"type": "Feature", "properties": {k: v for k, v in row.items() if k not in ("latitude", "longitude")},
                               "geometry": {"type": "Point", "coordinates": [lon[i], lat[i]]}})

    def write_geojson(name, feats):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f, separators=(",", ":"))

    def write_csv(name, data):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_geojson("ruter_linjer.geojson", lines)
    write_geojson("ruter_punkter.geojson", points)
    write_csv("ruter_punkter.csv", rows)
    write_csv("ruter_oversikt.csv", overview)
    write_geojson("ruter_utsnitt.geojson", spots)
    print(f"{len(spots)} utsnitt:")
    for f in spots:
        q = f["properties"]
        print(f"  {q['utsnitt']:20s} {q['type']:44s} t={q['tid_fra_s']:6.0f} s  WLS {q['wls_feil_m']:5.1f}  lost {q['lost_feil_m']:5.1f}  tett {q['tett_feil_m']:5.1f} m")
    print(f"Eksportert til {OUT}: {len(lines)} linjer, {len(rows)} punkter")
    for o in overview:
        if o["losning"] != "Fasit":
            print(f"  {o['kategori']:16s} {o['losning']:26s} P50 {o['p50_m']:5.2f}  P95 {o['p95_m']:5.2f}  score {o['score_m']:5.2f} m")


if __name__ == "__main__":
    main()
