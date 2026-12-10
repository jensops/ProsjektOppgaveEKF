"""Skisse av pipeline-diagrammet (mal for draw.io).

Boksene dimensjoneres etter teksten, ikke omvendt: hver etikett brytes
automatisk til boksbredden, og hoeyden foelger av antall linjer. Da kan
skriften skrus opp uten at teksten renner ut av boksene.

U er knappen for skriftstoerrelse: hoeyere U gir en fysisk mindre figur ved
samme punktstoerrelse, altsaa stoerre tekst naar figuren settes inn i oppgaven
i full tekstbredde. Kan overstyres uten aa redigere fila:
    FIG_U=1.9 python make_pipeline.py
Skriptet skriver til slutt ut hvor stor broedteksten blir ved 16 cm bredde,
og advarer hvis noe likevel ikke faar plass.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))

C_DATA = "#e3e3e3"
C_PRE = "#dbe9f6"
C_BASE = "#e9ddf5"
C_EKF = "#fde3c8"
C_POST = "#d8f0d8"
C_OUT = "#ffffff"
C_ALPHA = 0.45          # gjennomsiktighet paa gruppeboksene

# ---------------------------------------------------------------- skrift/skala
U = float(os.environ.get("FIG_U", "1.85"))   # datapunkter per tomme
FS_TITLE = 11.5         # foerste linje i en boks (fet)
FS_BODY = 10.5          # oevrige linjer
FS_CONT = 13.0          # overskrift paa en gruppe
FS_ARROW = 10.0         # etikett paa en pil
LINE_SP = 1.26          # linjeavstand som faktor av skriftstoerrelsen

# ------------------------------------------------------------------- geometri
XMAX = 14.0
GUTTER = 0.95           # venstre marg utenfor gruppene, til retur-sloeyfa
MARG_L = GUTTER + 0.15
MARG_R = 0.25
GAP_COL = 0.30
COLW = (XMAX - MARG_L - MARG_R - 2 * GAP_COL) / 3.0
CX = [MARG_L + COLW / 2 + i * (COLW + GAP_COL) for i in range(3)]

fig, ax = plt.subplots(figsize=(XMAX / U, 10.0))
ax.set_xlim(0, XMAX)
ax.set_ylim(-10.0 * U, 0)       # endelig verdi settes til slutt
ax.axis("off")
fig.canvas.draw()
_REND = fig.canvas.get_renderer()


def text_width(s, fs, bold=False):
    """Bredden av en tekststreng i datapunkter."""
    t = ax.text(0, 0, s, fontsize=fs, weight="bold" if bold else "normal")
    bb = t.get_window_extent(renderer=_REND)
    t.remove()
    inv = ax.transData.inverted()
    return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]


def line_height(fs):
    """Hoeyden av en tekstlinje i datapunkter."""
    return fs / 72.0 * LINE_SP * U


LH = line_height(FS_BODY)       # alle avstander maales i linjehoeyder, slik at
PAD_V = 0.36 * LH               # oppsettet foelger skriften naar U endres
PAD_H = 0.55 * LH
ARROW_V = 1.55 * LH             # loddrett pilavstand mellom bokser
ROW_GAP = 1.00 * LH             # avstand mellom rader inne i en gruppe


def over_white(color, alpha=C_ALPHA):
    """Fargen en gjennomsiktig gruppeboks faktisk faar mot hvit bakgrunn."""
    r, g, b = mcolors.to_rgb(color)
    return (alpha * r + (1 - alpha), alpha * g + (1 - alpha), alpha * b + (1 - alpha))


def tokens(s):
    """Del opp i ord; lange ord kan ogsaa brytes etter bindestrek."""
    out = []
    for word in s.split():
        parts = word.split("-")
        for i, pt in enumerate(parts):
            out.append(pt + "-" if i < len(parts) - 1 else pt)
    return out


def wrap(s, fs, bold, maxw):
    """Bryt en linje slik at ingen del er bredere enn maxw."""
    out, cur = [], ""
    for word in tokens(s):
        sep = "" if cur.endswith("-") else " "
        cand = (cur + sep + word) if cur else word
        if cur and text_width(cand, fs, bold) > maxw:
            out.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out or [""]


class Box:
    """En boks med ferdig brutt tekst; hoeyden foelger av linjeantallet."""

    def __init__(self, text, w, fc, ls="-", bold_first=True):
        self.w, self.fc, self.ls = w, fc, ls
        fs_t, fs_b = FS_TITLE, FS_BODY
        avail = w - 2 * PAD_H
        # Bryt teksten. Er et udelelig ord fortsatt for bredt, krympes skriften
        # i denne boksen til alt faar plass (ned til 70 % av normal stoerrelse).
        for _ in range(8):
            self.lines = []
            for i, raw in enumerate(text.split("\n")):
                bold = bold_first and i == 0
                fs = fs_t if bold else fs_b
                for ln in wrap(raw, fs, bold, avail):
                    self.lines.append((ln, fs, bold))
            over = max((text_width(ln, fs, bd) / avail
                        for ln, fs, bd in self.lines), default=0.0)
            if over <= 1.0 or fs_b <= 0.70 * FS_BODY:
                break
            k = max(1.0 / over, 0.70 * FS_BODY / fs_b)
            fs_t, fs_b = fs_t * k, fs_b * k
        self.h = 2 * PAD_V + sum(line_height(fs) for _, fs, _ in self.lines)
        self.cx = self.cy = None

    # kanter, brukt av pilene
    @property
    def top(self):
        return (self.cx, self.cy + self.h / 2)

    @property
    def bottom(self):
        return (self.cx, self.cy - self.h / 2)

    @property
    def left(self):
        return (self.cx - self.w / 2, self.cy)

    @property
    def right(self):
        return (self.cx + self.w / 2, self.cy)

    def place(self, cx, top):
        self.cx, self.cy = cx, top - self.h / 2
        return self

    def place_mid(self, cx, cy):
        self.cx, self.cy = cx, cy
        return self

    def draw(self):
        x, y = self.cx - self.w / 2, self.cy - self.h / 2
        ax.add_patch(FancyBboxPatch((x, y), self.w, self.h,
                                    boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=self.fc, ec="black", lw=1.1, ls=self.ls, zorder=3))
        hs = [line_height(fs) for _, fs, _ in self.lines]
        yy = self.cy + sum(hs) / 2
        for (ln, fs, bold), lh in zip(self.lines, hs):
            ax.text(self.cx, yy - lh / 2, ln, ha="center", va="center",
                    fontsize=fs, weight="bold" if bold else "normal", zorder=4)
            yy -= lh
        return self


def title_fit(title, x0=MARG_L, x1=XMAX - MARG_R):
    """Skriftstoerrelse og hoeyden paa stripa en gruppeoverskrift trenger.

    Overskriften krympes om noedvendig slik at den aldri stikker utenfor
    gruppeboksen. Hoeyden brukes til aa sette av plass over foerste rad, slik
    at pilene inn i raden ikke blir borte bak teksten.
    """
    fs = FS_CONT
    avail = (x1 - x0) - 0.45
    w = text_width(title, fs, True)
    if w > avail:
        fs *= avail / w
    return fs, line_height(fs) + 0.35 * LH


def container(boxes, title, fc, x0=MARG_L, x1=XMAX - MARG_R, pad=None):
    """Gruppeboks rundt et sett bokser, med overskrift som tilpasses bredden."""
    pad = 0.65 * LH if pad is None else pad
    fs, band = title_fit(title, x0, x1)
    top = max(b.cy + b.h / 2 for b in boxes) + band
    bot = min(b.cy - b.h / 2 for b in boxes) - pad
    ax.add_patch(FancyBboxPatch((x0, bot), x1 - x0, top - bot,
                                boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=fc, ec="#555555", lw=1.0, alpha=C_ALPHA, zorder=1))
    # Overskriften ligger over pilene som krysser stripa, med samme bakgrunn
    # som gruppeboksen, slik at pilene forsvinner pent bak teksten.
    ax.text(x0 + 0.22, top - 0.18 * LH, title, ha="left", va="top", fontsize=fs,
            weight="bold", color="#333333", zorder=7,
            bbox=dict(fc=over_white(fc), ec="none", pad=1.2))
    return top, bot


def label(p, text, rot=0, fs=FS_ARROW):
    ax.text(p[0], p[1], text, fontsize=fs, ha="center", va="center", style="italic",
            rotation=rot, bbox=dict(fc="white", ec="none", pad=1.5), zorder=6)


def arrow(p0, p1, text=None, ls="-", rad=0.0, tx=0.0, ty=0.0, rot=0):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", lw=1.2, ls=ls, color="black",
                                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0),
                zorder=5)
    if text:
        label(((p0[0] + p1[0]) / 2 + tx, (p0[1] + p1[1]) / 2 + ty), text, rot)


# ------------------------------------------------------------------- oppsett
y = -0.30

# ---- Data inn ----
inn = [Box("GNSS\ndevice_gnss.csv\npseudorange, Doppler, ADR, WLS", COLW, C_DATA),
       Box("IMU\ndevice_imu.csv\naccelerometer + gyro, ~100 Hz", COLW, C_DATA),
       Box("Base station\nNOAA CORS, RINEX\nSLAC / VDCY, 30 s", COLW, C_BASE)]
for b, cx in zip(inn, CX):
    b.place(cx, y)
y -= max(b.h for b in inn)

# ---- Forbehandling ----
row_a = [Box("Doppler velocity (3.4.4)\nMi 8 delay 0.25 s (3.4.8)", COLW, "white"),
         Box("IMU cleaning + common\ntimeline (3.4.1–3.4.2)", COLW, "white"),
         Box("Correction ε per satellite\n(3.7.2)", COLW, C_BASE)]
row_b = [Box("WLS outliers (3.4.5)\nmedian of 7 neighbours", COLW, "white"),
         Box("Phone mounting\nphone → car (3.4.3)", COLW, "white"),
         Box("Smooth 150 s + interpolate\nto phone epochs (3.7.3)", COLW, C_BASE)]
zupt = Box("ZUPT + start epoch\n(3.4.6–3.4.7)", COLW, "white")

# Pilene fra datakildene ned i foerste rad maa ha synlig skaft over
# gruppeboksen, saa avstanden settes av overskriftstripa.
PRE_TITLE = "Preprocessing (3.4)  /  Base station (3.7)"
_, band_pre = title_fit(PRE_TITLE)
top_a = y - max(ARROW_V, band_pre + 1.05 * LH)
for b, cx in zip(row_a, CX):
    b.place(cx, top_a)
top_b = top_a - max(b.h for b in row_a) - ROW_GAP
for b, cx in zip(row_b, CX):
    b.place(cx, top_b)
zupt.place(CX[0], top_b - max(b.h for b in row_b) - ROW_GAP)

pre_top, pre_bot = container(row_a + row_b + [zupt], PRE_TITLE, C_PRE)

for b, src in zip(row_a, inn):
    arrow(src.bottom, b.top)
for a, b in zip(row_a, row_b):
    arrow(a.bottom, b.top)
arrow(row_b[0].bottom, zupt.top)

# ---- Tett koblet EKF ----
W_INS, W_UPD = 3.9, 5.3
ins = Box("INS prediction (3.3)\nevery IMU sample\nP ← ΦPΦᵀ + Q", W_INS, "white")
upd = Box("GNSS update per satellite\npseudorange, Doppler, carrier phase\n"
          "clock + ISB, float ambiguity\nrobust weighting (3.6.5)", W_UPD, "white")
ekf_row_top = pre_bot - ARROW_V - 0.35
upd.place(XMAX - MARG_R - 0.35 - W_UPD / 2, ekf_row_top)
ins.place_mid(MARG_L + 0.35 + W_INS / 2, upd.cy)
ekf_top, ekf_bot = container([ins, upd], "Tightly coupled EKF (3.3, 3.6)", C_EKF)

gap_mid = (ins.right[0] + upd.left[0]) / 2
y_fwd, y_back = ins.cy + ins.h / 4, ins.cy - ins.h / 4
arrow((ins.right[0], y_fwd), (upd.left[0], y_fwd))
label((gap_mid, y_fwd + 0.75 * LH), "predicted ρ, ρ̇")
arrow((upd.left[0], y_back), (ins.right[0], y_back))
label((gap_mid, y_back - 0.75 * LH), "feedback δx")

# inn i INS: IMU-maalinger og initialisering/ZUPT
arrow(row_b[1].bottom, (ins.cx + 0.9, ins.top[1]), "f, ω", tx=0.55)
arrow(zupt.bottom, (ins.cx - 1.1, ins.top[1]))
# inn i GNSS-oppdateringen: basestasjonskorreksjon, og raa GNSS utenom forbehandlingen
arrow(row_b[2].bottom, (upd.cx + 1.5, upd.top[1]), "− ε", tx=0.40)
y_bypass = (pre_bot + ekf_top) / 2
# etiketten legges i det aapne beltet mellom gruppene, ikke oppaa rammekanten
label((ins.cx - 0.65, y_bypass), "init / ZUPT")
x_bypass = (row_a[0].right[0] + row_a[1].left[0]) / 2
ax.plot([inn[0].right[0], x_bypass, x_bypass, upd.cx],
        [inn[0].cy, inn[0].cy, y_bypass, y_bypass],
        ls=":", color="black", lw=1.3, zorder=5)
arrow((upd.cx, y_bypass), (upd.cx, upd.top[1]), ls=":")
label(((x_bypass + upd.cx) / 2, y_bypass), "raw PR, Doppler, ADR")

# ---- Etterbehandling ----
POSTW, W_LOOSE, W_OUT = 7.2, 3.8, 5.6
sm = Box("Forward + backward filter, combined (3.8.2–3.8.3)\n"
         "P_s = (P_f⁻¹ + P_b⁻¹)⁻¹", POSTW, "white")
sc = Box("Pass 1: screen residuals (3.8.1)\nremove PR > 5 m, Doppler > 1 m/s", POSTW, "white")
fb = Box("Fallback check (3.9.3)\nreject if > 50 m from fallback", POSTW, "white")
lo = Box("Loose EKF (3.5)\nDoppler-smoothed WLS", W_LOOSE, "white", ls="--")
out = Box("Position per epoch\n→ score (P50 + P95)/2 (3.9.1)", W_OUT, C_OUT)

post_cx = MARG_L + 1.00 + POSTW / 2
sm.place(post_cx, ekf_bot - ARROW_V - 0.30)
sc.place(post_cx, sm.bottom[1] - ROW_GAP)
fb.place(post_cx, sc.bottom[1] - ROW_GAP - 0.10)
lo.place_mid(XMAX - MARG_R - 0.30 - W_LOOSE / 2, fb.cy)
post_top, post_bot = container([sm, sc, fb, lo],
                               "Two passes and smoothing (3.8)  /  Submission (3.9.3)", C_POST)

arrow((sm.cx, ekf_bot), sm.top)
arrow(sm.bottom, sc.top)
arrow(sc.bottom, fb.top, "after pass 2", tx=1.35)
arrow(lo.left, fb.right, ls="--")

out.place(post_cx, post_bot - ARROW_V)
arrow(fb.bottom, (fb.cx, out.top[1]))

# retur-sloeyfe for runde 2: flaggede maalinger tas ut og filteret kjoeres paa nytt
x_loop = GUTTER / 2
ax.plot([sc.left[0], x_loop, x_loop, ins.left[0] - 0.35],
        [sc.cy, sc.cy, ins.cy, ins.cy], color="black", lw=1.2, zorder=5)
arrow((ins.left[0] - 0.35, ins.cy), ins.left)
label((x_loop, (sc.cy + ins.cy) / 2), "pass 2, flagged removed", rot=90)

BOXES = inn + row_a + row_b + [zupt, ins, upd, sm, sc, fb, lo, out]
for b in BOXES:
    b.draw()

# ---- endelig figurstoerrelse ----
y_bot = min(post_bot, out.cy - out.h / 2) - 0.30
ax.set_ylim(y_bot, 0.30)
fig.set_size_inches(XMAX / U, (0.30 - y_bot) / U)


def check_overflow():
    """Advar hvis en tekstlinje likevel stikker utenfor boksen sin."""
    fig.canvas.draw()
    bad = 0
    for b in BOXES:
        avail = b.w - 2 * PAD_H
        for ln, fs, bold in b.lines:
            w = text_width(ln, fs, bold)
            if w > avail + 1e-3:
                bad += 1
                print(f"  ADVARSEL: '{ln}' er {w:.2f} bred, boksen gir {avail:.2f}")
    return bad


if __name__ == "__main__":
    n = check_overflow()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"pipeline_skisse.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.04)
    w_in, h_in = fig.get_size_inches()
    print(f"ok  U={U:.2f}  {w_in:.2f} x {h_in:.2f} tommer (1:{h_in / w_in:.2f})  "
          f"brodtekst {FS_BODY:.1f} pt -> {FS_BODY * 6.3 / w_in:.1f} pt ved 16 cm bredde, "
          f"{n} advarsler")
