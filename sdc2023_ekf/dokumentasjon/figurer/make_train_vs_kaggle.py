"""Avstanden mellom treningsscore og Kaggle-score per metodetrinn (figur til 4.3).

    python sdc2023_ekf/dokumentasjon/figurer/make_train_vs_kaggle.py

Hvert trinn er en strek mellom to punkter: scoren pa treningssettet (156 turer
med fasit) og scoren pa Kaggles private del (40 testturer). Lengden pa streken
er gapet seksjon 4.3 beskriver og 5.4 forklarer - det vokser gjennom tett
kobling og basestasjon, og krymper igjen med to runder og glatter.

Tallene er de samme som i tabell 4.1 i rapporten. De kan ikke regnes ut lokalt:
Kaggle-kolonnen kommer fra innsendinger til konkurransen. Trinnet "+ phase sign
(Samsung A)" er utelatt her fordi det ikke har noen treningsscore, og dermed
ikke noe gap a vise.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# (navn, treningsscore, Kaggle privat) - tabell 4.1
STEPS = [
    ("WLS (baseline)",      4.51, 4.862),
    ("Loosely coupled",     3.59, 4.234),
    ("Tightly coupled",     2.75, 3.600),
    ("+ clock states (ISB)", 2.37, 3.132),
    ("+ base station",      1.57, 2.406),
    ("+ two passes",        1.51, 1.797),
    ("+ smoothing",         1.23, 1.474),
]

C_TRAIN = "#1baf7a"     # samme gronn som "Final solution" i CDF-figuren (4.2)
C_KAGGLE = "#2a78d6"
C_LINE = "#c9c9c9"


def figure_gap():
    names = [s[0] for s in STEPS]
    train = np.array([s[1] for s in STEPS])
    kaggle = np.array([s[2] for s in STEPS])
    gap = kaggle - train
    y = np.arange(len(STEPS))[::-1]      # forste trinn oeverst

    fig, ax = plt.subplots(figsize=(6.3, 3.6))   # 6.3 tommer = 16 cm, som figur 4.2
    for yi, a, b in zip(y, train, kaggle):
        ax.plot([a, b], [yi, yi], color=C_LINE, lw=3.0,
                solid_capstyle="round", zorder=2)
    ax.plot(train, y, "o", ms=7.5, color=C_TRAIN, mec="white", mew=1.4, zorder=3)
    ax.plot(kaggle, y, "o", ms=7.5, color=C_KAGGLE, mec="white", mew=1.4, zorder=3)

    # gapet skrevet ved siden av hver strek - det er selve poenget med figuren
    for yi, b, g in zip(y, kaggle, gap):
        ax.text(b + 0.13, yi, f"{g:+.2f}", ha="left", va="center",
                fontsize=9, color="#555555")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(0.8, 5.65)
    ax.set_xticks(np.arange(1, 6))
    ax.set_xlabel("Score (m)", fontsize=11)
    ax.tick_params(axis="x", labelsize=10)
    ax.grid(axis="x", color="#e8e8e8", lw=0.7, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.plot([], [], "o", ms=7.5, color=C_TRAIN, mec="white", mew=1.4,
            label="Train (156 trips)")
    ax.plot([], [], "o", ms=7.5, color=C_KAGGLE, mec="white", mew=1.4,
            label="Kaggle private (40 trips)")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5,
              handletextpad=0.3, borderaxespad=0.4)

    ax.set_title("Train and Kaggle score after each step; the line is the gap",
                 fontsize=11, color="#333333", pad=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"train_vs_kaggle.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    for n, g in zip(names, gap):
        print(f"{n:22s} gap {g:+.2f} m")


if __name__ == "__main__":
    figure_gap()
