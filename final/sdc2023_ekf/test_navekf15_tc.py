"""
Sammenlign tett koblet NavEKF15 (en maling per satellitt: pseudoavstand, Doppler og
baerebolgefase) med det lost koblede filteret (WLS-posisjon + Doppler-hastighet) pa en
tur, og lag et interaktivt kart med alle losningene. Det tett koblede filteret kjores som i
innsendingen til Kaggle (make_submission.py --base): klokketilstander, basestasjon og to runder.

    python sdc2023_ekf/test_navekf15_tc.py [tur] [telefon] [--no-map]

Kartet lagres som navekf15_tc_map.html i denne mappen (apne i nettleser).
"""
import argparse
import json
import os
import time

import numpy as np

import dgnss
import sdc2023 as sdc
import sdc2023_tc as tc

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("trip", nargs="?", default="2020-12-10-22-52-us-ca-sjc-c")
ap.add_argument("phone", nargs="?", default="pixel5")
ap.add_argument("--root", default=os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train"))
ap.add_argument("--no-map", action="store_true", help="hopp over kartet")
args = ap.parse_args()

P, S = tc.load_trip(args.root, args.trip, args.phone)
try:  # basestasjonskorreksjon; malinger uten korreksjon beholdes ukorrigert (som make_submission.py)
    S = dgnss.with_base(args.root, args.trip, args.phone, P, S, keep_uncorrected=True)
except Exception as e:
    print(f"Basedata mangler ({e!r}) - kjorer uten basestasjon")
E0 = sdc.evaluate(P, sdc.run_filter(P))
t0 = time.time()
est = tc.run_filter_tc(P, S)
E1 = sdc.evaluate(P, est)
print(f"{args.trip}/{args.phone}  ({time.time() - t0:.0f} s)")
print(f"Satellittmalinger brukt: {est['n_meas']} (herav fase: {est['n_phase']}), nedvektet: {est['n_down']} "
      f"({100 * est['n_down'] / max(est['n_meas'], 1):.1f} %)")

SOLUTIONS = [  # (navn, evaluering, feil-nokkel, posisjon-nokkel, farge)
    ("WLS", E0, "h_wls", "wls_deg", "#d1242f"),
    ("EKF løst koblet", E0, "h_ekf", "ekf_deg", "#1f6feb"),
    ("EKF tett koblet (base, to runder)", E1, "h_ekf", "ekf_deg", "#1a7f37"),
]
stats = {}
for name, E, key, _, _ in SOLUTIONS:
    h = E[key][np.isfinite(E[key])]
    stats[name] = (np.percentile(h, 50), np.percentile(h, 95), sdc.gsdc_score(h))
    print(f"{name.replace(chr(248), chr(111)):34s} P50={stats[name][0]:5.2f} m  P95={stats[name][1]:5.2f} m  score={stats[name][2]:5.2f} m")

if args.no_map:
    raise SystemExit(0)


# --- Interaktivt kart (Leaflet) ------------------------------------------------
def line(deg, color, weight, name):
    return {"type": "Feature", "properties": {"name": name, "color": color, "weight": weight},
            "geometry": {"type": "LineString", "coordinates": [[float(lon), float(lat)] for lat, lon in deg[:, :2]]}}


def points(deg, tg, h, step=1):
    """Klikkbare punkter med tidspunkt og feil mot fasit."""
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"t": float(t), "feil_m": float(e)},
         "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]}}
        for (lat, lon), t, e in list(zip(deg[:, :2], tg, h))[::step] if np.isfinite(e)]}


tg, ref_deg = E0["tg"], E0["ref_deg"]
layers = {"Fasit": json.dumps({"type": "FeatureCollection", "features": [line(ref_deg, "#000000", 3, "Fasit")]})}
pts = {}
for name, E, key, pos_key, color in SOLUTIONS:
    if name != "WLS":  # WLS er for hakkete til a tegnes som linje
        layers[name] = json.dumps({"type": "FeatureCollection", "features": [line(E[pos_key], color, 2.5, name)]})
    pts[name] = (json.dumps(points(E[pos_key], E["tg"], E[key])), color)

legend_rows = "".join(
    f'<tr><td><span style="background:{color}"></span>{name}</td>'
    f'<td>{stats[name][0]:.2f}</td><td>{stats[name][1]:.2f}</td><td><b>{stats[name][2]:.2f}</b></td></tr>'
    for name, _, _, _, color in SOLUTIONS)

js_layers = []
for name, gj in layers.items():
    js_layers.append(f'overlays[{json.dumps(name)}] = L.geoJSON({gj}, '
                     f'{{style: f => ({{color: f.properties.color, weight: f.properties.weight, opacity: 0.9}})}}).addTo(map);')
for name, (gj, color) in pts.items():
    shown = ".addTo(map)" if name == "WLS" else ""  # filterpunktene er av til man slar dem pa
    js_layers.append(
        f'overlays[{json.dumps(name + " (punkter, klikk for feil)")}] = L.geoJSON({gj}, {{pointToLayer: (f, ll) => '
        f'L.circleMarker(ll, {{radius: 3.5, color: "{color}", weight: 1, fillOpacity: 0.6}})'
        f'.bindPopup({json.dumps(name)} + "<br>t=" + f.properties.t.toFixed(1) + " s<br>feil mot fasit: " + '
        f'f.properties.feil_m.toFixed(2) + " m")}}){shown};')

html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>NavEKF15 tett koblet vs. fasit ({args.trip}/{args.phone})</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{{height:100%;margin:0}}
.legend{{background:#fff;padding:8px 12px;font:13px sans-serif;line-height:1.5;box-shadow:0 1px 4px rgba(0,0,0,.3);border-radius:4px}}
.legend span{{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}}
.legend table{{border-collapse:collapse}} .legend td,.legend th{{padding:1px 8px 1px 0;text-align:right}}
.legend td:first-child,.legend th:first-child{{text-align:left}}
.legend .title{{font-weight:bold;margin-bottom:4px}} .legend .note{{color:#555;font-size:11px;margin-top:4px}}</style>
</head><body>
<div id="map"></div>
<script>
var map = L.map('map', {{maxZoom: 21}});
// To kartkilder a bytte mellom. Flisene er skarpe til zoom 19; lenger inn forstorres de,
// slik at forskjeller pa under en meter mellom losningene blir synlige.
var esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
    attribution: 'Tiles &copy; Esri', maxNativeZoom: 19, maxZoom: 21}});
var esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
    attribution: 'Tiles &copy; Esri', maxNativeZoom: 19, maxZoom: 21}});
esri.addTo(map);

var overlays = {{}};
{chr(10).join(js_layers)}
L.control.layers({{"Esri gatekart": esri, "Esri satellitt": esriSat}}, overlays, {{collapsed: false}}).addTo(map);
map.fitBounds(overlays["Fasit"].getBounds(), {{padding: [20, 20]}});
L.control.scale({{imperial: false}}).addTo(map);

var legend = L.control({{position: 'bottomleft'}});
legend.onAdd = function() {{
    var div = L.DomUtil.create('div', 'legend');
    div.innerHTML = '<div class="title">{args.trip} / {args.phone}</div>' +
        '<table><tr><th><span style="background:#000"></span>Fasit</th><th>P50</th><th>P95</th><th>Score</th></tr>' +
        '{legend_rows}</table>' +
        '<div class="note">Horisontal feil mot fasit i meter. Score = snitt av P50 og P95.</div>';
    return div;
}};
legend.addTo(map);
</script>
</body></html>"""

html_path = os.path.join(HERE, "navekf15_tc_map.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Interaktivt kart lagret som {html_path} (apne i nettleser for a zoome/panorere)")
