"""
NavEKF15 mot Google Smartphone Decimeter Challenge 2023 (train), validert mot
fasit (NovAtel SPAN, ground_truth.csv).

Filteret kjores tett koblet, som i innsendingen til Kaggle (make_submission.py --base):
telefonens IMU (device_imu.csv) og en maling per satellitt fra device_gnss.csv (pseudoavstand,
Doppler og baerebolgefase), med klokketilstander, basestasjonskorreksjon og to runder.
Fasiten brukes bare til evaluering. Det lost koblede filteret (WLS-posisjon + Doppler-hastighet)
sammenlignes i test_navekf15_tc.py.

Kan kjores fra hvor som helst (ogsa med Run-knappen i VS Code):
    python sdc2023_ekf/test_navekf15_sdc2023.py [tur] [telefon] [--params fil.json]
    python sdc2023_ekf/test_navekf15_sdc2023.py 2021-01-04-21-50-us-ca-e1highway280driveroutea mi8
Plott og kart lagres i denne mappen.
"""
import argparse
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# PostGIS setter en systembred PROJ_LIB med for gammel proj.db; bruk rasterio sin.
_proj_dir = os.path.join(sys.prefix, "Lib", "site-packages", "rasterio", "proj_data")
if os.path.isdir(_proj_dir):
    os.environ["PROJ_LIB"] = _proj_dir
import contextily as ctx

import dgnss
import sdc2023 as sdc
import sdc2023_tc as tc

d2r, r2d = sdc.d2r, sdc.r2d
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("trip", nargs="?", default="2020-06-25-00-34-us-ca-mtv-sb-101")
ap.add_argument("phone", nargs="?", default="pixel4")
ap.add_argument("--root", default=os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train"))
ap.add_argument("--params", help="JSON-fil med filterparametere som overstyrer standardverdiene")
ap.add_argument("--no-plot", action="store_true", help="hopp over plottet (til batch-kjoring)")
args = ap.parse_args()

params = json.load(open(args.params)) if args.params else None

P, S = tc.load_trip(args.root, args.trip, args.phone)
try:  # basestasjonskorreksjon; malinger uten korreksjon beholdes ukorrigert (som make_submission.py)
    S = dgnss.with_base(args.root, args.trip, args.phone, P, S, keep_uncorrected=True)
except Exception as e:
    print(f"Basedata mangler ({e!r}) - kjorer uten basestasjon")
print(f"Kjorer NavEKF15 tett koblet over {len(P['t_all'])} tidssteg, start ved t={P['t_gnss'][P['start_ep']]:.0f} s ({args.trip}/{args.phone})...")
est = tc.run_filter_tc(P, S, params)
print("Ferdig.")

E = sdc.evaluate(P, est)
tg, ref_deg = E["tg"], E["ref_deg"]
h_ekf, h_wls = E["h_ekf"], E["h_wls"]

def row(label, x, unit):
    x = np.abs(x[np.isfinite(x)])
    print(f"{label:34s} RMSE={np.sqrt(np.mean(x**2)):7.2f}  P50={np.percentile(x, 50):7.2f}  P95={np.percentile(x, 95):7.2f} {unit}")

print(f"\n--- Feil mot fasit ({len(tg)} punkter, etter {sdc.T_SKIP_S:.0f}s) ---")
row("Horisontal posisjon, WLS (baseline)", h_wls, "m")
row("Horisontal posisjon, EKF", h_ekf, "m")
row("Hoyde, WLS (baseline)", E["err_wls"][2], "m")
row("Hoyde, EKF", E["err_ekf"][2], "m")
row("Horisontal hastighet, Doppler", E["vh_dop"], "m/s")
row("Horisontal hastighet, EKF", E["vh_ekf"], "m/s")
print(f"GSDC-score (snitt av P50 og P95): WLS={E['score_wls']:.2f} m, EKF={E['score_ekf']:.2f} m")

if args.no_plot:
    sys.exit(0)

# --- Plot: bane (med bakgrunnskart) og hoyde -------------------------------
# Kartfliser ligger i Web Mercator, sa punktene projiseres dit.
R_WM = 6378137.0
BASEMAP = ctx.providers.Esri.WorldStreetMap  # Kartverket dekker bare Norge
wls_deg, ekf_deg, v_ref = E["wls_deg"], E["ekf_deg"], E["v_ref"]

def to_webmerc(deg):
    return R_WM * deg[:, 1] * d2r, R_WM * np.log(np.tan(np.pi / 4 + deg[:, 0] * d2r / 2))

def fmt_lon(dec):
    return plt.FuncFormatter(lambda x, pos: f"{x / R_WM * r2d:.{dec}f}")

def fmt_lat(dec):
    return plt.FuncFormatter(lambda y, pos: f"{(2 * np.arctan(np.exp(y / R_WM)) - np.pi / 2) * r2d:.{dec}f}")

xy_ref, xy_wls, xy_ekf = to_webmerc(ref_deg), to_webmerc(wls_deg), to_webmerc(ekf_deg)

def plot_track(ax, m, zoom, ms, dec):
    ax.plot(xy_ref[0][m], xy_ref[1][m], "k-", lw=2.5, label="Fasit", zorder=3)
    ax.plot(xy_wls[0][m], xy_wls[1][m], ".", color="tab:red", markersize=ms, label="WLS", zorder=4)
    ax.plot(xy_ekf[0][m], xy_ekf[1][m], "-", color="tab:blue", lw=1.5, label="EKF", zorder=5)
    xs = np.concatenate([xy_ref[0][m], xy_wls[0][m], xy_ekf[0][m]])
    ys = np.concatenate([xy_ref[1][m], xy_wls[1][m], xy_ekf[1][m]])
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * 1.2 + 15
    xc, yc = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    ax.set_xlim(xc - half, xc + half)
    ax.set_ylim(yc - half, yc + half)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_formatter(fmt_lon(dec))
    ax.yaxis.set_major_formatter(fmt_lat(dec))
    ax.set_xlabel("Lengdegrad")
    ax.set_ylabel("Breddegrad")
    try:
        ctx.add_basemap(ax, source=BASEMAP, zoom=zoom, attribution_size=6)
    except Exception as e:
        print(f"Advarsel: kunne ikke hente bakgrunnskart ({e})")

# Utsnitt: 12 s rundt storste WLS-feil, blant punkter der bilen kjorer.
moving = np.where(np.hypot(*v_ref.T) > 10)[0]
k_worst = int(moving[np.argmax(h_wls[moving])])
zoom_sel = np.abs(tg - tg[k_worst]) <= 6.0

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.4])
ax_full, ax_zoom, ax_alt = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

plot_track(ax_full, np.ones(len(tg), dtype=bool), "auto", 2, 3)
ax_full.set_title("Bane")
ax_full.legend(loc="upper right")
plot_track(ax_zoom, zoom_sel, 17, 8, 4)
ax_zoom.set_title(f"Utsnitt: 12 s rundt storste WLS-feil ({h_wls[k_worst]:.1f} m)")

ax_alt.plot(tg, ref_deg[:, 2], "k-", lw=2, label="Fasit")
ax_alt.plot(tg, wls_deg[:, 2], color="tab:red", lw=0.8, label="WLS")
ax_alt.plot(tg, ekf_deg[:, 2], color="tab:blue", label="EKF")
ax_alt.set_xlabel("Tid [s]")
ax_alt.set_ylabel("Hoyde [m]")
ax_alt.set_title("Hoyde")
ax_alt.legend(loc="upper right")

plt.tight_layout()
png_path = os.path.join(HERE, "navekf15_sdc2023_result.png")
plt.savefig(png_path, dpi=130)
print(f"Plott lagret som {png_path}")

# --- Interaktivt kart (Leaflet), til fri zooming/panorering i nettleseren ----
def track_geojson():
    def line(deg, color, weight, name):
        return {"type": "Feature", "properties": {"name": name, "color": color, "weight": weight},
                "geometry": {"type": "LineString", "coordinates": [[float(lon), float(lat)] for lat, lon in deg[:, :2]]}}
    wls_points = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"t": float(t), "feil_m": float(h)},
         "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]}}
        for (lat, lon), t, h in zip(wls_deg[:, :2], tg, h_wls)]}
    lines = {"type": "FeatureCollection", "features": [
        line(ref_deg, "#000000", 3, "Fasit"),
        line(ekf_deg, "#1f6feb", 2, "EKF")]}
    return json.dumps(lines), json.dumps(wls_points)

lines_json, wls_json = track_geojson()
html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>NavEKF15 vs. fasit ({args.trip}/{args.phone})</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{{height:100%;margin:0}}
.legend{{background:#fff;padding:6px 10px;font:13px sans-serif;line-height:1.5}}
.legend span{{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}}</style>
</head><body>
<div id="map"></div>
<script>
var map = L.map('map');
// To kartkilder a bytte mellom - flisenes tegnede veibane stemmer ikke alltid
// noyaktig med den ekte veien (par-meter-nivå unoyaktighet er vanlig i
// bakgrunnskart), sa la brukeren selv sjekke om et gap mot fasit skyldes det.
// (OpenStreetMaps egen fliseserver blokkerer ofte innebygd bruk - droppet.)
var esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
    attribution: 'Tiles &copy; Esri', maxZoom: 19}});
var esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
    attribution: 'Tiles &copy; Esri', maxZoom: 19}});
esri.addTo(map);
L.control.layers({{"Esri gatekart": esri, "Esri satellitt": esriSat}}).addTo(map);

var lines = {lines_json};
var wlsPoints = {wls_json};
var layer = L.geoJSON(lines, {{style: f => ({{color: f.properties.color, weight: f.properties.weight}})}}).addTo(map);
L.geoJSON(wlsPoints, {{
    pointToLayer: (f, latlng) => L.circleMarker(latlng, {{radius: 4, color: "#d1242f", weight: 1, fillOpacity: 0.6}})
        .bindPopup("t=" + f.properties.t.toFixed(1) + " s<br>feil mot fasit: " + f.properties.feil_m.toFixed(2) + " m")
}}).addTo(map);
map.fitBounds(layer.getBounds(), {{padding: [20, 20]}});

var legend = L.control({{position: 'bottomleft'}});
legend.onAdd = function() {{
    var div = L.DomUtil.create('div', 'legend');
    div.innerHTML = '<span style="background:#000"></span>Fasit<br>' +
                     '<span style="background:#1f6feb"></span>EKF<br>' +
                     '<span style="background:#d1242f;border-radius:50%;width:8px;height:8px"></span>WLS (klikk for feil)';
    return div;
}};
legend.addTo(map);
</script>
</body></html>"""

html_path = os.path.join(HERE, "navekf15_sdc2023_map.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Interaktivt kart lagret som {html_path} (apne i nettleser for a zoome/panorere)")
