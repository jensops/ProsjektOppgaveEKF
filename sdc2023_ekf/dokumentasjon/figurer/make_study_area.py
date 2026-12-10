"""Studieomradefigur: California med de to omradene, og USA som innfelt lokalisering.

    python sdc2023_ekf/dokumentasjon/figurer/make_study_area.py

Utstrekningene er regnet ut fra fasitbanene i de 65 treningsrutene (ground_truth.csv):
  San Francisco-bukta   57 ruter, 133 opptak   lat 37.19-37.75   lon -122.42..-121.69
  Los Angeles            8 ruter,  23 opptak   lat 33.87-34.28   lon -118.71..-118.06
Kjor med --recompute for a regne dem ut pa nytt fra datasettet.

Bakgrunnskart hentes fra Esri World Gray Canvas via contextily og krever nett.
Delstatsgrensene til USA-innfellingen caches i figurer/data/us-states.json.

Merk: PROJ_LIB pa denne maskinen peker til PostgreSQL sin PROJ, som er for gammel og bryter
bade pyproj og GDAL. Variabelen fjernes for contextily lastes, slik at hver pakke bruker sin
egen innebygde PROJ-katalog.
"""
import json
import os
import sys
import urllib.request

os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data")
STATES_URL = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"

# (navn, lat_min, lat_max, lon_min, lon_max, ruter, opptak)
AREAS = [
    ("San Francisco Bay Area", 37.19, 37.75, -122.42, -121.69, 57, 133),
    ("Los Angeles", 33.87, 34.28, -118.71, -118.06, 8, 23),
]
CITIES = [
    [("San Francisco", 37.775, -122.419), ("Palo Alto", 37.442, -122.143),
     ("Mountain View", 37.386, -122.083), ("San Jose", 37.339, -121.895)],
    [("Los Angeles", 34.052, -118.244), ("Santa Monica", 34.019, -118.491),
     ("Sun Valley", 34.218, -118.371)],
]
CAL = dict(lon=(-125.2, -113.6), lat=(32.0, 42.4))   # hovedkartet
USA = dict(lon=(-127, -66), lat=(23.5, 50.5))        # innfelt lokalisering

RED = "#c3362b"
INK = "#2b2b2b"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def states():
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "us-states.json")
    if not os.path.exists(path):
        req = urllib.request.Request(STATES_URL, headers={"User-Agent": "figure-script"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
    out = []
    for feat in json.load(open(path, encoding="utf-8"))["features"]:
        g = feat["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out.append((feat["properties"]["name"], [np.asarray(p[0], float) for p in polys]))
    return out


def geo_aspect(ax, lat):
    """Riktig forhold mellom grader lengde og bredde pa denne breddegraden."""
    ax.set_aspect(1.0 / np.cos(np.radians(lat)))


def basemap(ax, zoom):
    try:
        import contextily as cx

        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.Esri.WorldGrayCanvas,
                       attribution="", zoom=zoom)
        return True
    except Exception as e:
        print("  (uten bakgrunnskart:", type(e).__name__, e, ")")
        return False


def frame(ax, lw=0.8, bare=False):
    """Tynn ramme. bare=True fjerner ogsa aksemerkene (brukes pa innfellingen)."""
    for s in ax.spines.values():
        s.set_linewidth(lw)
        s.set_color("#5a5a5a")
    if bare:
        ax.set_xticks([])
        ax.set_yticks([])


def ticks(ax, step_x, step_y, fs=7):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xt = np.arange(np.ceil(x0 / step_x) * step_x, x1, step_x)
    yt = np.arange(np.ceil(y0 / step_y) * step_y, y1, step_y)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{abs(v):g}°W" for v in xt], fontsize=fs, color=INK)
    ax.set_yticklabels([f"{v:g}°N" for v in yt], fontsize=fs, color=INK)
    ax.tick_params(length=2.5, width=0.7, pad=2, color="#5a5a5a")


def scalebar(ax, km, lat, xf=0.06, yf=0.045, fs=7):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    deg = km / (111.32 * np.cos(np.radians(lat)))
    x = x0 + xf * (x1 - x0)
    y = y0 + yf * (y1 - y0)
    ax.plot([x, x + deg], [y, y], color=INK, lw=2.6, solid_capstyle="butt", zorder=8,
            path_effects=[pe.withStroke(linewidth=4.6, foreground="white")])
    ax.text(x + deg / 2, y + 0.016 * (y1 - y0), f"{km} km", ha="center", va="bottom",
            fontsize=fs, color=INK, zorder=8, path_effects=HALO)


def north(ax, xf=0.93, yf=0.86):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + xf * (x1 - x0)
    y = y0 + yf * (y1 - y0)
    h = 0.075 * (y1 - y0)
    ax.annotate("", xy=(x, y + h), xytext=(x, y), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3,
                                path_effects=[pe.withStroke(linewidth=3, foreground="white")]))
    ax.text(x, y - 0.012 * (y1 - y0), "N", ha="center", va="top", fontsize=8.5,
            color=INK, zorder=8, path_effects=HALO)


def box(ax, a, lw=1.7):
    _, la0, la1, lo0, lo1, _, _ = a
    ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False,
                           ec=RED, lw=lw, zorder=7))


def main():
    fig = plt.figure(figsize=(10.0, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.30, 1.0], hspace=0.17, wspace=0.13,
                          left=0.055, right=0.985, top=0.945, bottom=0.065)

    # --- Hovedkart: California -------------------------------------------------
    axc = fig.add_subplot(gs[:, 0])
    axc.set_xlim(*CAL["lon"])
    axc.set_ylim(*CAL["lat"])
    geo_aspect(axc, 37.2)
    basemap(axc, 7)
    axc.set_xlim(*CAL["lon"])
    axc.set_ylim(*CAL["lat"])
    for a in AREAS:
        box(axc, a)
    ticks(axc, 3.0, 2.0)
    frame(axc)
    scalebar(axc, 200, 37.0)
    north(axc, xf=0.055, yf=0.86)
    axc.set_title("California", fontsize=12, fontweight="semibold", color=INK, pad=7)

    # USA innfelt i hovedkartet
    axu = axc.inset_axes([0.595, 0.735, 0.395, 0.245])
    axu.set_xlim(*USA["lon"])
    axu.set_ylim(*USA["lat"])
    geo_aspect(axu, 39)
    basemap(axu, 4)
    axu.set_xlim(*USA["lon"])
    axu.set_ylim(*USA["lat"])
    # California lagt oppa bakgrunnskartet
    for name, rings in states():
        if name != "California":
            continue
        for r in rings:
            axu.fill(r[:, 0], r[:, 1], fc=RED, ec=RED, lw=0.6, alpha=0.55, zorder=4)
    frame(axu, lw=0.7, bare=True)
    axu.text(0.5, -0.10, "United States", transform=axu.transAxes, ha="center",
             va="top", fontsize=7.5, color=INK)

    # --- Detaljkartene ---------------------------------------------------------
    axd = []
    for i, a in enumerate(AREAS):
        ax = fig.add_subplot(gs[i, 1])
        name, la0, la1, lo0, lo1, ruter, opptak = a
        mx, my = 0.09 * (lo1 - lo0), 0.09 * (la1 - la0)
        ax.set_xlim(lo0 - mx, lo1 + mx)
        ax.set_ylim(la0 - my, la1 + my)
        geo_aspect(ax, (la0 + la1) / 2)
        basemap(ax, 9)
        ax.set_xlim(lo0 - mx, lo1 + mx)
        ax.set_ylim(la0 - my, la1 + my)
        box(ax, a, lw=1.5)
        ytop = ax.get_ylim()[1]
        for cname, cla, clo in CITIES[i]:
            if lo0 - mx < clo < lo1 + mx and la0 - my < cla < la1 + my:
                ax.plot(clo, cla, "o", ms=3.4, color=INK, zorder=8,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
                up = cla < ytop - 0.13 * (la1 - la0)
                ax.text(clo, cla + (0.028 if up else -0.032) * (la1 - la0), cname,
                        ha="center", va="bottom" if up else "top", fontsize=7,
                        color=INK, zorder=8, path_effects=HALO)
        ticks(ax, 0.3, 0.2, fs=6.5)
        frame(ax)
        scalebar(ax, 10, (la0 + la1) / 2, xf=0.045, yf=0.035, fs=6.5)
        ax.set_title(f"{name}  —  {ruter} routes, {opptak} recordings",
                     fontsize=8.5, color=INK, pad=5)
        axd.append(ax)

    # --- Tynne ledelinjer fra rammene til detaljkartene ------------------------
    for a, ax in zip(AREAS, axd):
        _, la0, la1, lo0, lo1, _, _ = a
        con = ConnectionPatch(xyA=(lo1, (la0 + la1) / 2), coordsA=axc.transData,
                              xyB=(0.0, 0.5), coordsB=ax.transAxes,
                              arrowstyle="-|>", color=RED, lw=1.0, zorder=12,
                              shrinkA=3, shrinkB=4, mutation_scale=11,
                              connectionstyle="arc3,rad=0.08")
        fig.add_artist(con)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"study_area.{ext}"), dpi=300, bbox_inches="tight",
                    facecolor="white")
    print("skrev study_area.png og study_area.pdf")
    plt.close(fig)


def recompute():
    import pandas as pd
    import sdc2023 as sdc

    root = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
    rows = []
    for trip in sorted(os.listdir(root)):
        ph = sorted(os.listdir(os.path.join(root, trip)))
        gt = os.path.join(root, trip, ph[0], "ground_truth.csv")
        if not os.path.exists(gt):
            continue
        d = pd.read_csv(gt, usecols=["LatitudeDegrees", "LongitudeDegrees"])
        rows.append((len(ph), d.LatitudeDegrees.min(), d.LatitudeDegrees.max(),
                     d.LongitudeDegrees.min(), d.LongitudeDegrees.max()))
    df = pd.DataFrame(rows, columns=["phones", "la0", "la1", "lo0", "lo1"])
    for name, g in (("San Francisco Bay Area", df[df.la1 >= 36.0]),
                    ("Los Angeles", df[df.la1 < 36.0])):
        print(f'("{name}", {g.la0.min():.2f}, {g.la1.max():.2f}, {g.lo0.min():.2f}, '
              f'{g.lo1.max():.2f}, {len(g)}, {int(g.phones.sum())}),')


if __name__ == "__main__":
    if "--recompute" in sys.argv:
        sys.path.insert(0, os.path.join(HERE, "..", ".."))
        recompute()
    else:
        main()
