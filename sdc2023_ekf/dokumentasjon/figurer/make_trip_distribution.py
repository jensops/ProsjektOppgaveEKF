"""Fordeling av score per tur for den endelige losningen (figur til kapittel 4.6).

    python sdc2023_ekf/dokumentasjon/figurer/make_trip_distribution.py

Hver tur gir ett tall: score = (P50 + P95) / 2 av den horisontale feilen.
Feilene per epoke leses fra sdc2023_ekf/kart/data/ (laget av make_map_viewer.py),
feltet e_tight = endelig losning (tett + base + to runder + glatter). Samme kilde
som CDF-en i make_coupling_cdf.py, slik at de to figurene viser samme tall.

Samsung A-turene tegnes i egen farge: poenget med figuren er at halen til hoyre
nesten bare bestaar av dem, slik kapittel 5.3 og 5.5 argumenterer.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "kart", "data")

# Samme inndeling som i sdc2023_ekf/pooled_score.py og tabell 4.3
SAMSUNG_A = {"sm-a217m", "sm-a226b", "sm-a205u", "sm-a325f",
             "sm-a505g", "sm-a505u", "sm-a600t", "samsunga325g", "samsunga32"}

C_REST = "#1baf7a"      # samme gronn som "Final solution" i CDF-figuren (4.2)
C_SAMA = "#d6453f"
BIN_M = 0.25
XMAX_M = 7.25


def load_trip_scores():
    """Ett (score, er_samsung_a) per tur."""
    out = []
    for fn in sorted(glob.glob(os.path.join(DATA, "*.js"))):
        s = open(fn, encoding="utf-8").read()
        d = json.loads(s[s.index("(") + 1: s.rindex(")")])
        e = np.array([np.nan if v is None else v for v in d["e_tight"]], float)
        e = e[np.isfinite(e)]
        if len(e) == 0:
            continue
        p50, p95 = np.percentile(e, 50), np.percentile(e, 95)
        out.append(((p50 + p95) / 2.0, d["phone"] in SAMSUNG_A))
    return out


def figure_trips():
    rows = load_trip_scores()
    sc = np.array([r[0] for r in rows])
    is_a = np.array([r[1] for r in rows])
    n = len(sc)

    fig, ax = plt.subplots(figsize=(6.3, 3.9))   # 6.3 tommer = 16 cm, som figur 4.2
    bins = np.arange(0, XMAX_M + BIN_M, BIN_M)
    ax.hist([sc[~is_a], sc[is_a]], bins=bins, stacked=True,
            color=[C_REST, C_SAMA], edgecolor="white", linewidth=0.6, zorder=3)

    med = np.median(sc)
    ax.axvline(med, color="#444444", lw=1.1, ls=(0, (5, 4)), zorder=4)
    ax.text(med + 0.12, ax.get_ylim()[1] * 0.97, f"median {med:.2f} m",
            ha="left", va="top", fontsize=9, color="#444444")

    ax.set_xlim(0, XMAX_M)
    ax.set_xticks(np.arange(0, XMAX_M, 1))
    ax.set_xlabel("Score per trip, (P50 + P95) / 2  (m)", fontsize=11)
    ax.set_ylabel("Number of trips", fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(axis="y", color="#e8e8e8", lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # tegnforklaring og noekkeltall i samme hjorne, slik som i CDF-figuren
    n_a = int(is_a.sum())
    ax.bar(0, 0, color=C_REST, label=f"Other phones ({n - n_a} trips)")
    ax.bar(0, 0, color=C_SAMA, label=f"Samsung A ({n_a} trips)")
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5,
                    handlelength=1.1, borderaxespad=0.6)
    leg.set_zorder(5)

    txt = (f"mean {sc.mean():.2f} m\n"
           f"{(sc < 1).sum()} trips below 1 m\n"
           f"{(sc < 2).sum()} trips below 2 m\n"
           f"{(sc > 3).sum()} trips above 3 m")
    ax.text(0.985, 0.60, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="#333333", linespacing=1.55)

    ax.set_title(f"Final solution per trip, {n} training trips",
                 fontsize=11, color="#333333", pad=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"trip_distribution.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print(f"{n} turer   median {med:.2f}   snitt {sc.mean():.2f}   "
          f"<1 m {(sc < 1).sum()}   <2 m {(sc < 2).sum()}   >3 m {(sc > 3).sum()}")
    print(f"Samsung A: {n_a} turer, av de 6 verste er "
          f"{int(is_a[np.argsort(-sc)[:6]].sum())} Samsung A")


if __name__ == "__main__":
    figure_trips()
