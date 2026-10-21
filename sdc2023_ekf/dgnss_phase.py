"""
Basestasjonskorreksjon av baerebolgefasen: grunnlaget for dobbeltdifferensiert fase med
flyttalls-ambiguiteter (Motooka, NAVIGATION 2026, lign. 4).

Basen maler fasen til de samme satellittene. Trekkes geometrisk avstand og satellittklokke fra,
star det igjen basens klokke + basens ambiguitet + feil i satellittbane, satellittklokke og
atmosfaere. Feilene er nesten like hos telefonen noen mil unna, og trekkes fra telefonens fase
(enkeltdifferanse telefon - base). Filteret loser deretter en fri klokke per signaltype i hver
epoke (sdc2023_tc, ddPhase=True). Det er det samme som a differensiere mot en referansesatellitt:
klokkene til bade telefon og base forsvinner, og igjen star

    fase = geometrisk avstand + konstant ambiguitet (telefon - base) + stoy

Ambiguiteten er da virkelig konstant fram til et fasebrudd, og kan holdes nesten fast i filteret.

Basedata: NOAA CORS, RINEX 2.11 med 30 s mellom epokene (samme filer som dgnss.py; den pakkede
.gz-filen ligger allerede i basestasjon/). Korreksjonen interpoleres lineaert mellom to
paafolgende baseepoker i samme bue (ingen brudd hos basen); utenfor det blir den NaN, og
telefonens fase for den satellitten brukes ikke. GLONASS brukes ikke (ulik bolgelengde per satellitt).

    python sdc2023_ekf/dgnss_phase.py      # test pa en tur, med og uten basefase
"""
import os

import numpy as np
import pandas as pd

import dgnss
import sdc2023 as sdc
import sdc2023_tc as tc

C = tc.C_MPS
WAVELEN = {"GPS_L1_CA": C / 1575.42e6, "GAL_E1_C_P": C / 1575.42e6,
           "GPS_L5_Q": C / 1176.45e6, "GAL_E5A_Q": C / 1176.45e6}
# RINEX 2: (system, kode, fase) -> signaltype hos telefonen
BASE_OBS2 = {("G", "C1", "L1"): "GPS_L1_CA", ("G", "C5", "L5"): "GPS_L5_Q",
             ("E", "C1", "L1"): "GAL_E1_C_P", ("E", "C5", "L5"): "GAL_E5A_Q"}
SLIP_M = 0.15         # sprang i basens fase (utover det felles for alle satellitter) som regnes som brudd
MAX_STEP = 1.5        # storste avstand mellom baseepoker det interpoleres over, i antall intervaller
CACHE_DIR = os.path.join(sdc.REPO, "sdc2023_cache_dgnss_ph")


def read_rinex2_obs(path):
    """Les kode og fase (L1/E1 og L5/E5a, GPS og Galileo) fra en RINEX 2.11-fil
    -> DataFrame(t [unix, UTC], const, svid, signal, P [m], L [sykler], lli)."""
    types, rows = [], []
    with open(path) as f:
        for line in f:
            if "# / TYPES OF OBSERV" in line:
                types += line[6:60].split()
            if "END OF HEADER" in line:
                break
        nlin = (len(types) + 4) // 5
        want = {}
        for (sys_, ct, lt), sig in BASE_OBS2.items():
            if ct in types and lt in types:
                want.setdefault(sys_, []).append((types.index(ct), types.index(lt), sig))
        while True:
            line = f.readline()
            if not line:
                break
            if len(line) < 32 or not line[29:32].strip():
                continue
            flag, ns = int(line[28]), int(line[29:32])
            if flag > 1:
                for _ in range(ns):
                    f.readline()
                continue
            yy = int(line[1:3])
            ts = pd.Timestamp(year=2000 + yy, month=int(line[4:6]), day=int(line[7:9]), hour=int(line[10:12]), minute=int(line[13:15]))
            t = ts.value / 1e9 + float(line[15:26]) - dgnss.LEAP_S
            sats = line[32:68].rstrip("\n")
            while len(sats) < 3 * ns:
                sats = sats.ljust(36 * ((len(sats) + 35) // 36)) + f.readline()[32:68].rstrip("\n")
            for k in range(ns):
                sid = sats[3 * k:3 * k + 3]
                txt = "".join(f.readline().rstrip("\n").ljust(80) for _ in range(nlin))
                sys_ = "G" if sid[0] == " " else sid[0]
                for ic, il, sig in want.get(sys_, ()):
                    pv, lv = txt[16 * ic:16 * ic + 14].strip(), txt[16 * il:16 * il + 14].strip()
                    if not pv or not lv or float(pv) < 1e7:
                        continue
                    lli = txt[16 * il + 14].strip()
                    rows.append((t, dgnss.CONST_OF[sys_], int(sid[1:]), sig, float(pv), float(lv), int(lli) if lli else 0))
    return pd.DataFrame(rows, columns=["t", "const", "svid", "signal", "P", "L", "lli"])


def base_day(stn, day):
    """Basens kode og fase for et dogn. Bruker den pakkede filen fra dgnss.base_day() (lastes ned
    hvis den mangler) og lagrer resultatet som <navn>_ph.pkl ved siden av."""
    import gzip
    import subprocess
    d = os.path.join(dgnss.BASE_DIR, stn)
    name = f"{stn}{day.dayofyear:03d}0.{day.year % 100:02d}"
    pq = os.path.join(d, name + "_ph.pkl")
    if os.path.exists(pq):
        return pd.read_pickle(pq)
    gz = os.path.join(d, name + "d.gz")
    if not os.path.exists(gz):
        dgnss._download(f"{dgnss.NOAA}/rinex/{day.year}/{day.dayofyear:03d}/{stn}/{name}d.gz", gz)
    crx = os.path.join(d, name + "d")
    with gzip.open(gz, "rb") as fi, open(crx, "wb") as fo:
        fo.write(fi.read())
    subprocess.run([dgnss.CRX2RNX, "-f", crx], check=True, cwd=d)
    df = read_rinex2_obs(os.path.join(d, name + "o"))
    df.to_pickle(pq)
    os.remove(crx)
    os.remove(os.path.join(d, name + "o"))
    return df


def base_for_span(stn, t0_unix, t1_unix, margin_s=300.0):
    days = pd.date_range(pd.Timestamp(t0_unix - margin_s + dgnss.LEAP_S, unit="s").normalize(),
                         pd.Timestamp(t1_unix + margin_s + dgnss.LEAP_S, unit="s").normalize(), freq="D")
    b = pd.concat([base_day(stn, d) for d in days], ignore_index=True)
    return b[(b["t"] >= t0_unix - margin_s) & (b["t"] <= t1_unix + margin_s)]


def corrections(base, g, r_base):
    """Fasekorreksjon per satellitt, signal og baseepoke [m], delt i buer uten brudd.
    Satellittposisjon, -klokke og atmosfaeremodell hentes fra telefonens rader (som i dgnss.corrections)."""
    sv_cols = tc.SAT_COLS[8:11]
    g = g.copy()
    g["t"] = g["utcTimeMillis"].to_numpy() / 1000.0
    rho = np.linalg.norm(g[sv_cols].to_numpy() - g[dgnss.WLS_COLS].to_numpy(), axis=1)
    g["tt"] = g["t"] - np.where(np.isfinite(rho), rho, 22.0e6) / C
    out = []
    rov = {k: v for k, v in g.groupby(["ConstellationType", "Svid", "SignalType"])}
    for (const, svid, signal), b in base.groupby(["const", "svid", "signal"]):
        r = rov.get((const, svid, signal))
        if r is None or len(r) < 2:
            continue
        r = r.drop_duplicates("utcTimeMillis").dropna(subset=["SvClockBiasMeters", "IonosphericDelayMeters", "TroposphericDelayMeters"])
        if len(r) < 2:
            continue
        tr = r["tt"].to_numpy()
        tb, Pb = b["t"].to_numpy(), b["P"].to_numpy()
        clk = np.interp(tb - 0.075, tr, r["SvClockBiasMeters"].to_numpy())
        ttb = tb - (Pb + clk) / C
        i = np.clip(np.searchsorted(tr, ttb), 1, len(tr) - 1)
        ok = (ttb >= tr[0]) & (ttb <= tr[-1]) & ((tr[i] - tr[i - 1]) <= dgnss.MAX_SAT_GAP_S)
        if not ok.any():
            continue
        ttb, tb, Pb = ttb[ok], tb[ok], Pb[ok]
        Lb, lli = b["L"].to_numpy()[ok] * WAVELEN[signal], b["lli"].to_numpy()[ok]

        def at(col):
            return np.interp(ttb, tr, r[col].to_numpy())

        sv = np.column_stack([at(c) for c in sv_cols])
        rng = np.linalg.norm(sv - r_base, axis=1) + tc.OMGE * (sv[:, 0] * r_base[1] - sv[:, 1] * r_base[0]) / C
        sc, iono, trop = at("SvClockBiasMeters"), at("IonosphericDelayMeters"), at("TroposphericDelayMeters")
        eps_c = Pb + sc - rng - iono - trop
        eps_p = Lb + sc - rng + iono - trop  # ionosfaeren virker med motsatt fortegn pa fasen
        out.append(pd.DataFrame(dict(t=tb, const=const, svid=svid, signal=signal, eps_c=eps_c, eps_p=eps_p, lli=lli)))
    if not out:
        return pd.DataFrame(columns=["t", "const", "svid", "signal", "arc", "eps_p"])
    c = pd.concat(out, ignore_index=True)
    # Basens klokke (felles for alle satellitter i en epoke) anslas fra koden og trekkes fra begge, sa
    # tallene blir sma. Det som er igjen av den er felles for alle satellittene og havner i filterets klokke.
    c["eps_c"] -= c.groupby("signal")["eps_c"].transform("median")
    clk = c[np.abs(c["eps_c"]) < 1e5].groupby("t")["eps_c"].median()
    c["eps_c"] -= c["t"].map(clk)
    c["eps_p"] -= c["t"].map(clk)
    c = c[np.isfinite(c["eps_p"])].sort_values(["const", "svid", "signal", "t"]).reset_index(drop=True)

    dt_base = float(np.median(np.diff(np.sort(c["t"].unique())))) if c["t"].nunique() > 1 else 30.0
    key = c["const"] * 1000 + c["svid"] + c["signal"].map({s: i for i, s in enumerate(WAVELEN)}) * 100000
    same = key.eq(key.shift())
    dt = c["t"].diff()
    d = c["eps_p"].diff().where(same & (dt <= MAX_STEP * dt_base))
    # Endringen fra forrige epoke, minus det som er felles for alle (basens klokke): brudd hvis stor
    jump = d - d.groupby(c["t"]).transform("median")
    new_arc = ~same | (dt > MAX_STEP * dt_base) | ((c["lli"] & 1) == 1) | (jump.abs() > SLIP_M)
    c["arc"] = new_arc.cumsum()
    # Hver bue forskyves sa den ligger rundt kodekorreksjonen (bare for a fa sma tall; ambiguiteten tar resten)
    c["eps_p"] -= (c["eps_p"] - c["eps_c"]).groupby(c["arc"]).transform("median")
    n_arc = c.groupby("arc")["t"].transform("size")
    c = c[n_arc >= 2]
    c.attrs["dt_base"] = dt_base
    return c[["t", "const", "svid", "signal", "arc", "eps_p"]].reset_index(drop=True)


def apply(g, corr):
    """Fasekorreksjonen interpolert til telefonens epoker, en verdi per rad i S (NaN der den mangler).
    Det interpoleres bare mellom to paafolgende baseepoker i samme bue."""
    dt_base = corr.attrs.get("dt_base", 30.0)
    key = pd.MultiIndex.from_frame(g[["ConstellationType", "Svid", "SignalType"]])
    eps = np.full(len(g), np.nan)
    t_r = g["utcTimeMillis"].to_numpy() / 1000.0
    for k, c in corr.groupby(["const", "svid", "signal"]):
        m = np.where(np.asarray(key == k))[0]
        if not len(m) or len(c) < 2:
            continue
        tb, e, arc = c["t"].to_numpy(), c["eps_p"].to_numpy(), c["arc"].to_numpy()
        i = np.clip(np.searchsorted(tb, t_r[m], side="right"), 1, len(tb) - 1)
        w = (t_r[m] - tb[i - 1]) / (tb[i] - tb[i - 1])
        ok = (w >= 0.0) & (w <= 1.0) & (arc[i] == arc[i - 1]) & ((tb[i] - tb[i - 1]) <= MAX_STEP * dt_base)
        eps[m[ok]] = (1.0 - w[ok]) * e[i - 1][ok] + w[ok] * e[i][ok]
    return eps


def trip_correction(root, trip, phone, P, S):
    """Fasekorreksjon [m] per maling i S (NaN der den mangler). Lagres i sdc2023_cache_dgnss_ph/."""
    path = os.path.join(CACHE_DIR, f"{os.path.basename(os.path.normpath(root))}__{trip}__{phone}.npy")
    if os.path.exists(path):
        return np.load(path)
    g = dgnss.rover_rows(os.path.join(root, trip, phone), S)
    t0, t1 = g["utcTimeMillis"].iloc[0] / 1000.0, g["utcTimeMillis"].iloc[-1] / 1000.0
    stn = dgnss.station_for(np.degrees(np.nanmedian(P["r_wls_rad"][:, 0])))
    eps = apply(g, corrections(base_for_span(stn, t0, t1), g, dgnss.station_pos(stn, t0)))
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(path, eps)
    return eps


def with_base_phase(root, trip, phone, P, S):
    """S med basekorrigert pseudoavstand (dgnss.with_base) og basekorrigert fase. Fase uten korreksjon
    brukes ikke. Kjor filteret med params=dict(ddPhase=True)."""
    S2 = dgnss.with_base(root, trip, phone, P, S)
    eps = trip_correction(root, trip, phone, P, S)
    S2["phc"] = S["phc"] - eps
    S2["ph_ok"] = S["ph_ok"] & np.isfinite(eps)
    return S2


def main():
    import sys
    root = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
    trip = sys.argv[1] if len(sys.argv) > 1 else "2020-12-10-22-52-us-ca-sjc-c"
    phones = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pixel5", "pixel4xl", "mi8"]
    for phone in phones:
        P, S = tc.load_trip(root, trip, phone)
        eps = trip_correction(root, trip, phone, P, S)
        print(f"\n{phone}: fasekorreksjon for {100 * np.isfinite(eps).mean():.0f} % av malingene "
              f"({100 * (np.isfinite(eps) & S['ph_ok']).sum() / max(S['ph_ok'].sum(), 1):.0f} % av gyldig fase)")
        for name, Sx, prm in [("base (kode)", dgnss.with_base(root, trip, phone, P, S), None),
                              ("base (kode + fase, DD)", with_base_phase(root, trip, phone, P, S), dict(ddPhase=True))]:
            E = sdc.evaluate(P, tc.run_filter_tc(P, Sx, prm))
            h = E["h_ekf"][np.isfinite(E["h_ekf"])]
            print(f"  {name:24s} P50={np.percentile(h, 50):5.2f}  P95={np.percentile(h, 95):5.2f}  score={sdc.gsdc_score(h):5.2f} m")


if __name__ == "__main__":
    main()
