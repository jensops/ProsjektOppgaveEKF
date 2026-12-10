"""Figur 2 (loose vs tight blokkdiagram) og figur 3 (CDF av horisontal feil).

    python sdc2023_ekf/dokumentasjon/figurer/make_coupling_cdf.py

CDF-en bruker per-epoke-feilene i sdc2023_ekf/kart/data/ (laget av make_map_viewer.py):
e_wls = WLS, e_loose = lost koblet, e_tight = endelig losning (tett + base + to runder + glatter).
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "kart", "data")

C_DATA = "#e3e3e3"
C_GNSS = "#dbe9f6"
C_EKF = "#fde3c8"


def box(ax, x, y, w, h, lines, fc, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec="black", lw=1.1, zorder=3))
    sp = 0.32
    n = len(lines)
    for i, ln in enumerate(lines):
        yy = y + h / 2 + (n - 1) / 2 * sp - i * sp
        ax.text(x + w / 2, yy, ln, ha="center", va="center", zorder=4,
                fontsize=fs if i == 0 else fs - 1.5, weight="bold" if i == 0 else "normal")


def arrow(ax, p0, p1, text=None, tx=0.0, ty=0.0, rad=0.0):
    ax.annotate("", xy=p1, xytext=p0, zorder=5,
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="black", shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + tx, (p0[1] + p1[1]) / 2 + ty, text, fontsize=8.5,
                style="italic", ha="center", va="center", zorder=6,
                bbox=dict(fc="white", ec="none", pad=1.0))


def coupling_panel(ax, tight):
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    ax.set_title("Tightly coupled" if tight else "Loosely coupled", fontsize=12, weight="bold")

    box(ax, 0.2, 8.0, 3.0, 1.1, ["GNSS receiver", "per satellite"], C_DATA)
    box(ax, 3.8, 8.0, 3.0, 1.1, ["IMU", "acc + gyro, ~100 Hz"], C_DATA)

    if tight:
        box(ax, 0.2, 5.5, 3.0, 1.5, ["Raw measurements", "pseudorange, Doppler,", "carrier phase"], C_GNSS)
        arrow(ax, (1.7, 8.0), (1.7, 7.0))
        upd = ["EKF update", "one row per satellite", "clock + ISB, float ambiguity"]
    else:
        box(ax, 0.2, 5.5, 3.0, 1.5, ["WLS + Doppler LS", "solved per epoch", "(needs ≥ 4 satellites)"], C_GNSS)
        arrow(ax, (1.7, 8.0), (1.7, 7.0), "raw measurements", ty=0.0)
        upd = ["EKF update", "6 measurements:", "position + velocity (NED)"]

    box(ax, 3.8, 5.5, 3.0, 1.5, ["INS prediction", "strapdown mechanization", "P ← ΦPΦᵀ + Q"], C_EKF)
    arrow(ax, (5.3, 8.0), (5.3, 7.0), "f, ω")

    box(ax, 0.2, 2.6, 3.0, 1.6, upd, C_EKF)
    if tight:
        arrow(ax, (1.7, 5.5), (1.7, 4.2), "ρ, ρ̇, Φ")
        arrow(ax, (3.8, 6.0), (3.2, 3.9), "predicted ρ̂, Doppler", tx=0.55, ty=0.15)
    else:
        arrow(ax, (1.7, 5.5), (1.7, 4.2), "r, v")
        arrow(ax, (3.8, 6.0), (3.2, 3.9), "predicted r̂, v̂", tx=0.55, ty=0.15)
    arrow(ax, (3.2, 3.0), (5.3, 5.5), "feedback δx", tx=0.75, ty=-0.25, rad=0.25)

    box(ax, 1.9, 0.3, 3.2, 1.0, ["Navigation solution", "position, velocity, attitude"], "white")
    arrow(ax, (1.7, 2.6), (2.6, 1.3))


def figure_coupling():
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.2))
    coupling_panel(axs[0], tight=False)
    coupling_panel(axs[1], tight=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"loose_vs_tight.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_errors():
    e = {"e_wls": [], "e_loose": [], "e_tight": []}
    files = sorted(glob.glob(os.path.join(DATA, "*.js")))
    for fn in files:
        s = open(fn, encoding="utf-8").read()
        d = json.loads(s[s.index("(") + 1: s.rindex(")")])
        for k in e:
            e[k].append(np.array([np.nan if v is None else v for v in d[k]], float))
    return len(files), {k: np.concatenate(v) for k, v in e.items()}


XMAX_M = 10.0       # hvor langt feilaksen gaar; halen bortenfor staar i tabellen


def figure_cdf():
    """Kumulativ fordeling av horisontal feil, lagd for aa leses raskt.

    Figuren tegnes i endelig stoerrelse (16 cm bred), slik at punktstoerrelsene
    her er de leseren faktisk ser - ingen nedskalering i oppgaven.
    Y-aksen er prosent og sier hva den viser, de to interessante nivaaene (50 %
    og 95 %) har egne linjer, og tallene staar i en liten tabell i stedet for i
    en lang tekstforklaring.
    """
    n_trips, e = load_errors()
    series = [("WLS", "e_wls", "#2a78d6"),
              ("Loosely coupled", "e_loose", "#eb6834"),
              ("Final solution", "e_tight", "#1baf7a")]

    fig, ax = plt.subplots(figsize=(6.3, 4.15))   # 6.3 tommer = 16 cm
    rows, n_ep = [], 0
    for name, k, c in series:
        h = np.sort(e[k][np.isfinite(e[k])])
        n_ep = len(h)
        p = np.arange(1, len(h) + 1) / len(h) * 100.0
        p50, p95 = np.percentile(h, 50), np.percentile(h, 95)
        tail = 100.0 * (h > XMAX_M).mean()
        ax.plot(h, p, color=c, lw=2.2, zorder=3, solid_capstyle="round")
        ax.plot([p50, p95], [50, 95], "o", ms=7, color=c, mec="white", mew=1.6, zorder=4)
        rows.append((name, c, p50, p95, (p50 + p95) / 2, tail))
        print(f"{name:16s} P50 {p50:6.2f}  P95 {p95:6.2f}  "
              f"score {(p50 + p95) / 2:6.2f}  >{XMAX_M:.0f} m {tail:5.2f} %  n={len(h)}")

    # de to nivaaene scoren bygger paa, markert i selve plottet; aksemerkene
    # 50 og 95 sier hva linjene er, saa bare medianen trenger en egen etikett
    for q in (50, 95):
        ax.axhline(q, color="#9a9a9a", lw=0.9, ls=(0, (5, 4)), zorder=1)
    ax.text(XMAX_M - 0.05, 51.4, "median", ha="right", va="bottom", fontsize=9, color="#555555")

    ax.set_xlim(0, XMAX_M)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, XMAX_M + 0.1, 2))
    ax.set_yticks([0, 25, 50, 75, 95])
    ax.set_xlabel("Horizontal error (m)", fontsize=11)
    ax.set_ylabel("Epochs below this error (%)", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(axis="x", color="#e8e8e8", lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # Tabellen erstatter tegnforklaringen: navn, farge og tall paa samme linje.
    x_sw, x_name, x_cols = 2.35, 2.80, (5.95, 7.15, 8.40, 9.98)
    y0, dy, fs_tab = 41.0, 9.0, 9.0
    for x, t in zip(x_cols, ("P50", "P95", "score", "> 10 m")):
        ax.text(x, y0, t, ha="right", va="center", fontsize=fs_tab, color="#333333", weight="bold")
    ax.plot([x_sw, XMAX_M], [y0 - dy * 0.45] * 2, color="#cccccc", lw=0.9, zorder=2)
    for i, (name, c, p50, p95, score, tail) in enumerate(rows):
        yy = y0 - dy * (i + 1)
        ax.plot([x_sw, x_sw + 0.42], [yy, yy], color=c, lw=2.6,
                solid_capstyle="round", zorder=3)
        ax.text(x_name, yy, name, ha="left", va="center", fontsize=fs_tab)
        for x, v in zip(x_cols, (f"{p50:.2f}", f"{p95:.2f}", f"{score:.2f}", f"{tail:.1f} %")):
            ax.text(x, yy, v, ha="right", va="center", fontsize=fs_tab)
    ax.text(x_sw, y0 - dy * 4.1, "metres;  score = (P50 + P95) / 2",
            ha="left", va="center", fontsize=8.5, color="#777777", style="italic")

    ax.set_title(f"Horizontal error, {n_trips} training trips ({n_ep // 1000} k epochs pooled)",
                 fontsize=11, color="#333333", pad=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"cdf_error.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    figure_coupling()
    figure_cdf()
