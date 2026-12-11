"""Referansesystemet og armene ut til telefonene (figur til kapittel 5.7).

    python sdc2023_ekf/dokumentasjon/figurer/make_lever_arm.py

Poenget figuren skal gjore: fasiten males ikke der telefonen ligger.
Referanseantenna, SPAN-enheten og telefonen sitter tre forskjellige steder i
bilen, og banen maa flyttes fra det ene punktet til det andre for den kan
sammenlignes med telefonens posisjon.

Panel (a) er bilen fra siden med de tre punktene og armene mellom dem.
Panel (b) er dashbordet, der flere telefoner star ved siden av hverandre og
hver av dem har sin egen arm.

Tegnet etter figur 3 og 4 i Fu et al. (2020), ikke gjengitt fra dem. Dette er
en prinsippskisse: den eneste maalte verdien er armen paa 1.3 m fra
SPAN-enheten opp til antenna, som er eksempelverdien Fu et al. oppgir.
Resten er ikke i maalestokk.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))

C_BODY = "#c9d6e2"
C_BODY_EDGE = "#5d7a94"
C_GLASS = "#e2eef9"
C_DASH = "#aeb7c0"
C_GROUND = "#8a8a8a"
C_ANT = "#eb6834"          # referanseantenne
C_IMU = "#1f3a5f"          # SPAN-enheten
C_PHONE = "#f2c94c"        # telefon
C_DIM = "#333333"          # maalsetting
C_CAB = "#f2f4f6"
C_FRAME = "#b9bec4"

FS_LAB = 8.2
FS_DIM = 7.6
FS_TAG = 9.0

LEAD = dict(arrowstyle="-", color="#666666", lw=0.8,
            shrinkA=2, shrinkB=2)


def marker_box(ax, x, y, w, h, colour, round_size=0.03):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=%g" % round_size,
                                facecolor=colour, edgecolor="#222222", lw=0.8,
                                zorder=9))


# ------------------------------------------------------------------- panel (a)
def panel_side(ax):
    XL, XR, YB, YT = -0.35, 5.15, -0.70, 2.44
    ax.set_xlim(XL, XR)
    ax.set_ylim(YB, YT)
    ax.axis("off")

    ax.plot([XL + 0.05, XR - 0.05], [0, 0], color=C_GROUND, lw=1.3, zorder=1)
    for x in np.arange(XL + 0.12, XR - 0.05, 0.26):
        ax.plot([x, x - 0.08], [0, -0.08], color=C_GROUND, lw=0.6, zorder=1)

    body = [(0.14, 0.40), (0.10, 1.02), (0.34, 1.14), (0.66, 1.58),
            (1.02, 1.64), (3.08, 1.64), (3.52, 1.52), (4.02, 1.10),
            (4.46, 1.02), (4.64, 0.86), (4.66, 0.40)]
    ax.add_patch(Polygon(body, closed=True, facecolor=C_BODY,
                         edgecolor=C_BODY_EDGE, lw=1.1, zorder=3))
    for win in ([(0.80, 1.20), (0.82, 1.56), (1.74, 1.58), (1.74, 1.20)],
                [(1.84, 1.20), (1.84, 1.58), (2.94, 1.58), (2.94, 1.20)],
                [(3.04, 1.20), (3.04, 1.58), (3.48, 1.50), (3.92, 1.16)]):
        ax.add_patch(Polygon(win, closed=True, facecolor=C_GLASS,
                             edgecolor=C_BODY_EDGE, lw=0.6, zorder=4))
    for wx in (1.05, 3.55):
        ax.add_patch(Circle((wx, 0.33), 0.33, facecolor="#2b2b2b",
                            edgecolor="#141414", lw=0.8, zorder=5))
        ax.add_patch(Circle((wx, 0.33), 0.14, facecolor="#9aa3ab",
                            edgecolor="none", zorder=6))

    ant = (2.00, 1.72)
    imu = (2.00, 0.42)
    pho = (3.70, 1.12)

    # antenna staar paa en liten fot paa taket
    ax.plot([ant[0], ant[0]], [1.64, ant[1] - 0.05], color="#222222", lw=1.6,
            zorder=8)
    marker_box(ax, ant[0], ant[1], 0.34, 0.13, C_ANT, round_size=0.05)
    marker_box(ax, imu[0], imu[1], 0.26, 0.20, C_IMU)
    marker_box(ax, pho[0], pho[1], 0.11, 0.26, C_PHONE, round_size=0.03)

    # loddrett arm antenne - SPAN, den ene verdien som er dokumentert
    ax.annotate("", xy=(ant[0], ant[1] - 0.09), xytext=(imu[0], imu[1] + 0.12),
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.18,head_length=0.40",
                                mutation_scale=13, color=C_DIM, lw=1.0),
                zorder=10)
    ax.text(ant[0] + 0.13, 1.07, "1.3 m", fontsize=FS_DIM, color=C_DIM,
            ha="left", va="center", zorder=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    # armen ut til telefonen
    ax.plot([imu[0], pho[0]], [imu[1], pho[1]], color=C_DIM, lw=1.1,
            ls=(0, (4, 2.6)), zorder=8)
    ang = np.degrees(np.arctan2(pho[1] - imu[1], pho[0] - imu[0]))
    ax.text(2.80, 0.88, "lever arm", fontsize=FS_DIM, color=C_DIM,
            style="italic", ha="center", va="center", rotation=ang,
            rotation_mode="anchor", zorder=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    ax.annotate("Reference antenna", xy=(ant[0] - 0.16, ant[1] + 0.03),
                xytext=(1.05, 2.22), fontsize=FS_LAB, ha="center",
                va="center", arrowprops=LEAD, zorder=12)
    ax.annotate("Phone", xy=(pho[0] + 0.07, pho[1] + 0.06),
                xytext=(4.50, 1.82), fontsize=FS_LAB, ha="center",
                va="center", arrowprops=LEAD, zorder=12)
    ax.annotate("SPAN IMU", xy=(imu[0] - 0.14, imu[1] - 0.05),
                xytext=(0.95, -0.42), fontsize=FS_LAB, ha="center",
                va="center", arrowprops=LEAD, zorder=12)

    # retningspiler
    ox, oy = 4.05, -0.50
    arr = dict(arrowstyle="-|>,head_width=0.16,head_length=0.36",
               mutation_scale=12, color="#555555", lw=1.0)
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + 0.34, oy), **arr))
    ax.add_patch(FancyArrowPatch((ox, oy), (ox, oy + 0.32), **arr))
    ax.text(ox + 0.40, oy, "forward", fontsize=FS_DIM, color="#555555",
            ha="left", va="center")
    ax.text(ox - 0.06, oy + 0.18, "up", fontsize=FS_DIM, color="#555555",
            ha="right", va="center")

    ax.text(XL + 0.10, YT - 0.08, "(a)", fontsize=FS_TAG, fontweight="bold",
            color="#333333", ha="left", va="top")


# ------------------------------------------------------------------- panel (b)
def panel_dash(ax):
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 3.14)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.22, 0.95), 2.56, 1.95,
                                boxstyle="round,pad=0,rounding_size=0.10",
                                facecolor=C_CAB, edgecolor=C_BODY_EDGE,
                                lw=1.1, zorder=2))
    ax.add_patch(FancyBboxPatch((0.38, 1.95), 2.24, 0.83,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=C_GLASS, edgecolor=C_BODY_EDGE,
                                lw=0.7, zorder=3))
    ax.add_patch(Rectangle((0.30, 1.55), 2.40, 0.40, facecolor=C_DASH,
                           edgecolor=C_BODY_EDGE, lw=0.7, zorder=4))
    ax.add_patch(Circle((0.78, 1.26), 0.23, facecolor="none",
                        edgecolor="#4a4a4a", lw=2.0, zorder=5))
    ax.add_patch(Circle((0.78, 1.26), 0.055, facecolor="#4a4a4a",
                        edgecolor="none", zorder=5))

    xs = (1.55, 1.90, 2.25)
    for x in xs:
        ax.add_patch(Rectangle((x - 0.03, 1.80), 0.06, 0.18,
                               facecolor="#4a4a4a", edgecolor="none", zorder=5))
        marker_box(ax, x, 2.14, 0.17, 0.34, C_PHONE, round_size=0.03)

    ax.annotate("", xy=(xs[0], 2.56), xytext=(xs[-1], 2.56),
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.16,head_length=0.36",
                                mutation_scale=12, color=C_DIM, lw=0.9),
                zorder=8)
    ax.text(1.90, 2.68, "lateral offset", fontsize=FS_DIM, color=C_DIM,
            ha="center", va="bottom", zorder=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    ax.text(1.50, 0.60, "Phones on the dashboard", fontsize=FS_LAB,
            color="#222222", ha="center", va="center")

    arr = dict(arrowstyle="-|>,head_width=0.16,head_length=0.36",
               mutation_scale=12, color="#555555", lw=1.0)
    ax.add_patch(FancyArrowPatch((0.45, 0.22), (1.00, 0.22), **arr))
    ax.text(1.08, 0.22, "right", fontsize=FS_DIM, color="#555555",
            ha="left", va="center")

    ax.text(0.10, 3.06, "(b)", fontsize=FS_TAG, fontweight="bold",
            color="#333333", ha="left", va="top")


# ----------------------------------------------------------------------- figur
def figure_lever_arm():
    fig = plt.figure(figsize=(6.3, 2.45))        # 6.3 tommer = 16 cm
    ax_a = fig.add_axes([0.010, 0.060, 0.615, 0.900])
    ax_b = fig.add_axes([0.655, 0.060, 0.335, 0.900])
    panel_side(ax_a)
    panel_dash(ax_b)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "lever_arm." + ext), dpi=200,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("skrev lever_arm.png og lever_arm.pdf")


if __name__ == "__main__":
    figure_lever_arm()
