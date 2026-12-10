"""Oversiktsfigur til innledningen: problemet og losningen i ett bilde.

    python sdc2023_ekf/dokumentasjon/figurer/make_intro_scene.py

Panel (a) viser hvorfor GNSS alene ikke holder i by: noen satellitter sees
direkte, en kommer bare via refleksjon (flerveis), og en er sperret av et bygg
(NLOS). Panel (b) viser hvorfor IMU-en hjelper: GNSS er absolutt men stoyete,
IMU-en er glatt men drifter, og EKF-en slaar dem sammen.

Figuren er en prinsippskisse. Den inneholder ingen maalte tall, og skal ikke
leses som et resultat - resultatene staar i kapittel 4.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------- farger
C_SKY = "#dde9f3"
C_HAZE = "#cfdeeb"
C_BG_BLD = "#c2d2df"          # bygg langt bak
C_BLD = "#8ea5ba"             # bygg i forgrunnen
C_BLD_EDGE = "#5d7a94"
C_WIN = "#b7cde0"             # morkt vindu
C_WIN_LIT = "#f2c94c"         # opplyst vindu
C_ROAD = "#4a4a4a"
C_CAR = "#2a78d6"             # samme blaa som de andre figurene
C_CAR_DARK = "#1b5699"
C_GLASS = "#cfe3f7"
C_TREE = "#3f8f5a"
C_TRUNK = "#6b4a33"

C_LOS = "#1b7a4f"             # direkte sikt
C_MP = "#e8a33d"              # flerveis
C_NLOS = "#c0392b"            # sperret
C_NAVY = "#1f3a5f"            # IMU
C_EKF_FILL = "#fde3c8"        # samme oransje som pipeline-figuren
C_EKF_EDGE = "#e08a2e"
C_PANEL = "#f6f7f8"
C_FRAME = "#b9bec4"

FS_BOX = 9.5
FS_SMALL = 8.0
FS_TINY = 7.2


# ----------------------------------------------------------------- byggeklosser
def building(ax, x0, y0, w, h, cols, rows, seed, face=C_BLD, edge=C_BLD_EDGE):
    """Et bygg med et rutenett av vinduer, der noen er opplyst."""
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=face, edgecolor=edge,
                           lw=0.8, zorder=3))
    rng = np.random.default_rng(seed)
    mx, my = w * 0.14, h * 0.07
    cw = (w - 2 * mx) / cols
    ch = (h - 2 * my) / rows
    ww, wh = cw * 0.52, min(ch * 0.42, cw * 0.52)
    for i in range(cols):
        for j in range(rows):
            cx = x0 + mx + i * cw + (cw - ww) / 2
            cy = y0 + my + j * ch + (ch - wh) / 2
            col = C_WIN_LIT if rng.random() < 0.28 else C_WIN
            ax.add_patch(Rectangle((cx, cy), ww, wh, facecolor=col,
                                   edgecolor="none", zorder=4))


def satellite(ax, x, y, angle=0.0, s=1.0):
    """Liten satellitt: kropp i gull, to solcellepaneler."""
    parts = []
    bw, bh = 0.30 * s, 0.26 * s
    parts.append(Rectangle((-bw / 2, -bh / 2), bw, bh, facecolor=C_WIN_LIT,
                           edgecolor="#8a6d1f", lw=0.7))
    pw, ph, gap = 0.52 * s, 0.20 * s, 0.05 * s
    for sign in (-1, 1):
        px = sign * (bw / 2 + gap) - (pw if sign < 0 else 0)
        parts.append(Rectangle((px, -ph / 2), pw, ph, facecolor="#3d5a80",
                               edgecolor="#22384f", lw=0.6))
        for k in range(1, 6):
            xx = px + pw * k / 6.0
            parts.append(Rectangle((xx, -ph / 2), 0.012 * s, ph,
                                   facecolor="#22384f", edgecolor="none"))
    tr = Affine2D().rotate_deg(angle).translate(x, y) + ax.transData
    for p in parts:
        p.set_transform(tr)
        p.set_zorder(6)
        ax.add_patch(p)


def car(ax, cx, y0):
    """Enkel personbil sett fra siden, med telefonen i frontruta."""
    ax.add_patch(FancyBboxPatch((cx - 1.30, y0 + 0.16), 2.60, 0.52,
                                boxstyle="round,pad=0,rounding_size=0.16",
                                facecolor=C_CAR, edgecolor=C_CAR_DARK,
                                lw=0.9, zorder=6))
    cabin = [(cx - 0.92, y0 + 0.62), (cx - 0.52, y0 + 1.22),
             (cx + 0.46, y0 + 1.22), (cx + 0.86, y0 + 0.62)]
    ax.add_patch(Polygon(cabin, closed=True, facecolor=C_CAR,
                         edgecolor=C_CAR_DARK, lw=0.9, zorder=6))
    glass = [(cx - 0.78, y0 + 0.70), (cx - 0.46, y0 + 1.12),
             (cx + 0.40, y0 + 1.12), (cx + 0.72, y0 + 0.70)]
    ax.add_patch(Polygon(glass, closed=True, facecolor=C_GLASS,
                         edgecolor="none", zorder=7))
    for dx in (-0.74, 0.74):
        ax.add_patch(Circle((cx + dx, y0 + 0.14), 0.26, facecolor="#222222",
                            edgecolor="#111111", lw=0.7, zorder=8))
        ax.add_patch(Circle((cx + dx, y0 + 0.14), 0.11, facecolor="#9aa3ab",
                            edgecolor="none", zorder=9))
    # telefonen, med et svakt skjaer slik at straalene har et tydelig mal
    ax.add_patch(Circle((cx - 0.10, y0 + 1.24), 0.42, facecolor=C_WIN_LIT,
                        alpha=0.30, edgecolor="none", zorder=7))
    ax.add_patch(FancyBboxPatch((cx - 0.21, y0 + 1.02), 0.22, 0.40,
                                boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=C_WIN_LIT, edgecolor="#8a6d1f",
                                lw=0.6, zorder=9))


def tree(ax, x, y0, s=1.0):
    ax.add_patch(Rectangle((x - 0.07 * s, y0), 0.14 * s, 0.55 * s,
                           facecolor=C_TRUNK, edgecolor="none", zorder=7))
    for dx, dy, r in ((0.0, 0.95, 0.46), (-0.30, 0.72, 0.34), (0.30, 0.74, 0.33)):
        ax.add_patch(Circle((x + dx * s, y0 + dy * s), r * s, facecolor=C_TREE,
                            edgecolor="none", zorder=8))


# ------------------------------------------------------------------- panel (a)
def panel_scene(ax):
    W, H = 13.48, 10.0
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.add_patch(Rectangle((0, 0), W, H, facecolor=C_SKY, edgecolor="none",
                           zorder=0))

    # bygg langt bak
    for x0, w, h in ((0.0, 2.2, 4.3), (2.4, 1.6, 3.4), (4.4, 2.0, 5.0),
                     (6.8, 1.7, 3.8), (8.8, 2.4, 4.6), (11.6, 1.9, 3.9)):
        ax.add_patch(Rectangle((x0, 1.6), w, h, facecolor=C_BG_BLD,
                               edgecolor="#aebecd", lw=0.6, zorder=2))

    # bygg i forgrunnen
    building(ax, 0.55, 1.6, 2.95, 6.6, cols=3, rows=9, seed=1)
    building(ax, 8.55, 1.6, 2.35, 5.9, cols=3, rows=8, seed=2)
    building(ax, 10.95, 1.6, 2.10, 4.6, cols=3, rows=6, seed=3)

    # vei
    ax.add_patch(Rectangle((0, 0), W, 1.6, facecolor=C_ROAD, edgecolor="none",
                           zorder=5))
    for x in np.arange(0.3, W, 1.25):
        ax.add_patch(Rectangle((x, 0.42), 0.62, 0.10, facecolor="#f2f2f2",
                               edgecolor="none", zorder=6))

    tree(ax, 10.55, 1.6, s=1.0)
    cx, y0 = 6.55, 1.55
    car(ax, cx, y0)
    ant = (cx - 0.10, y0 + 1.30)          # der straalene moter telefonen

    # satellitter
    sats = {"left": (1.95, 9.15, -14.0), "mid": (5.35, 9.45, 8.0),
            "right": (9.65, 9.25, -9.0)}
    for x, y, a in sats.values():
        satellite(ax, x, y, angle=a, s=1.05)

    # direkte sikt
    for key in ("mid", "right"):
        sx, sy, _ = sats[key]
        ax.plot([sx, ant[0]], [sy - 0.22, ant[1]], color=C_LOS, lw=1.5,
                solid_capstyle="round", zorder=10)

    # flerveis: fra midtsatellitten via veggen paa hoyre bygg
    sx, sy, _ = sats["mid"]
    refl = (8.55, 5.05)
    ax.plot([sx + 0.1, refl[0]], [sy - 0.22, refl[1]], color=C_MP, lw=1.5,
            ls=(0, (5, 3)), solid_capstyle="round", zorder=10)
    ax.plot([refl[0], ant[0]], [refl[1], ant[1]], color=C_MP, lw=1.5,
            ls=(0, (5, 3)), solid_capstyle="round", zorder=10)
    ax.add_patch(Circle(refl, 0.11, facecolor="white", edgecolor=C_MP,
                        lw=1.1, zorder=11))

    # sperret: stoppes av venstre bygg, svak prikkelinje videre
    sx, sy, _ = sats["left"]
    t = (3.50 - sx) / (ant[0] - sx)
    hit = (3.50, sy - 0.22 + t * (ant[1] - (sy - 0.22)))
    ax.plot([sx, hit[0]], [sy - 0.22, hit[1]], color=C_NLOS, lw=1.5,
            solid_capstyle="round", zorder=10)
    ax.plot([hit[0], ant[0]], [hit[1], ant[1]], color="#8a8a8a", lw=0.8,
            ls=(0, (1, 2.4)), zorder=9)
    ax.plot([hit[0]], [hit[1]], marker="X", ms=9.5, color=C_NLOS,
            mec="white", mew=1.0, zorder=12)

    ax.text(0.30, H - 0.45, "(a)", fontsize=FS_BOX, fontweight="bold",
            color="#333333", va="top", ha="left", zorder=13)
    ax.add_patch(FancyBboxPatch((0.04, 0.04), W - 0.08, H - 0.08,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                facecolor="none", edgecolor=C_FRAME, lw=0.9,
                                zorder=14))


# ------------------------------------------------------------------- panel (b)
def labelled_box(ax, x0, y0, w, h, title, lines, note, colour):
    """Boks med farget tittelfelt, innhold og en kort kursiv kommentar."""
    hh = 0.92
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor=colour, lw=1.3,
                                zorder=3))
    ax.add_patch(Rectangle((x0 + 0.03, y0 + h - hh), w - 0.06, hh - 0.06,
                           facecolor=colour, edgecolor="none", zorder=4))
    ax.text(x0 + w / 2, y0 + h - hh / 2 - 0.02, title, fontsize=FS_BOX,
            fontweight="bold", color="white", ha="center", va="center",
            zorder=5)
    n = len(lines)
    top = y0 + h - hh - 0.38
    bot = y0 + 1.10
    for i, ln in enumerate(lines):
        yy = top - (top - bot) * (i / max(n - 1, 1))
        ax.text(x0 + w / 2, yy, ln, fontsize=FS_SMALL, color="#222222",
                ha="center", va="center", zorder=5)
    ax.text(x0 + w / 2, y0 + 0.55, note, fontsize=FS_TINY, color=colour,
            style="italic", ha="center", va="center", zorder=5)


def panel_blocks(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.04, 0.04), 9.92, 9.92,
                                boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=C_PANEL, edgecolor=C_FRAME, lw=0.9,
                                zorder=0))

    labelled_box(ax, 0.45, 5.80, 4.45, 3.70, "GNSS",
                 ["pseudorange", "Doppler", "carrier phase"],
                 "absolute, but noisy", C_LOS)
    labelled_box(ax, 0.45, 1.20, 4.45, 3.50, "IMU",
                 ["accelerometer", "gyroscope", "≈ 100 Hz"],
                 "smooth, but drifts", C_NAVY)

    ax.add_patch(FancyBboxPatch((5.95, 4.70), 3.40, 2.30,
                                boxstyle="round,pad=0,rounding_size=0.14",
                                facecolor=C_EKF_FILL, edgecolor=C_EKF_EDGE,
                                lw=1.4, zorder=3))
    ax.text(7.65, 6.32, "EKF", fontsize=11.0, fontweight="bold",
            color="#222222", ha="center", va="center", zorder=5)
    ax.text(7.65, 5.42, "GNSS/INS\nfusion", fontsize=FS_SMALL,
            color="#333333", ha="center", va="center", linespacing=1.3,
            zorder=5)

    arrow = dict(arrowstyle="-|>,head_width=0.34,head_length=0.68",
                 mutation_scale=14, color="#333333", lw=1.3, zorder=6)
    ax.add_patch(FancyArrowPatch((4.98, 7.40), (5.88, 6.55),
                                 connectionstyle="arc3,rad=-0.28", **arrow))
    ax.add_patch(FancyArrowPatch((4.98, 3.40), (5.88, 5.05),
                                 connectionstyle="arc3,rad=0.28", **arrow))
    ax.add_patch(FancyArrowPatch((7.65, 4.58), (7.65, 3.50), **arrow))
    ax.text(7.65, 2.65, "position\nvelocity\nattitude", fontsize=FS_SMALL,
            color="#222222", ha="center", va="center", linespacing=1.45,
            zorder=5)

    ax.text(0.38, 9.55, "(b)", fontsize=FS_BOX, fontweight="bold",
            color="#333333", va="top", ha="left", zorder=7)


# ----------------------------------------------------------------------- figur
def figure_intro():
    fig = plt.figure(figsize=(6.3, 3.35))        # 6.3 tommer = 16 cm
    ax_a = fig.add_axes([0.010, 0.135, 0.600, 0.850])
    ax_b = fig.add_axes([0.640, 0.135, 0.350, 0.850])
    panel_scene(ax_a)
    panel_blocks(ax_b)

    handles = [
        Line2D([], [], color=C_LOS, lw=1.6, label="Line of sight"),
        Line2D([], [], color=C_MP, lw=1.6, ls=(0, (5, 3)), label="Multipath"),
        Line2D([], [], color=C_NLOS, lw=1.6, marker="X", ms=7.5,
               mec="white", mew=0.8, label="Blocked (NLOS)"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.0),
               ncol=3, frameon=False, fontsize=FS_SMALL, handlelength=2.0,
               columnspacing=1.6, handletextpad=0.5)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "intro_scene." + ext), dpi=200,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("skrev intro_scene.png og intro_scene.pdf")


if __name__ == "__main__":
    figure_intro()
