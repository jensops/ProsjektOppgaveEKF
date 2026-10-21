"""
Basestasjonskorreksjon av pseudoavstandene (DGNSS), etter Suzuki (gsdc2023, correct_pseudorange.m).

En fast stasjon med kjent posisjon maler de samme satellittene. Det som star igjen hos basen nar
geometrisk avstand, satellittklokke og modellverdiene for atmosfaeren er trukket fra, er feilen i
satellittbane, satellittklokke og atmosfaeremodell. Den er nesten lik hos telefonen noen mil unna,
og trekkes fra telefonens pseudoavstander (etter glatting over et par minutter).

Erstatter dgnss_corr.py (forste forsok), som hadde to feil:
  - satellittklokken i device_gnss.csv er ulik for L1 og L5 pa samme satellitt (0.4-2.6 m, den
    inneholder satellittens signalforsinkelse); basen fikk L1-verdien for begge
  - satellittposisjonen ble hentet pa mottakstidspunktet, uten hensyn til basens klokkefeil

Krever bare basens RINEX-observasjoner. Satellittposisjon, -klokke og atmosfaeremodell hentes fra
telefonens device_gnss.csv, per satellitt og signal, og interpoleres pa sendetidspunktet.

    python sdc2023_ekf/dgnss.py          # test pa turen der basedata allerede ligger i rtklib/base/
"""
import os

import numpy as np
import pandas as pd

import sdc2023 as sdc
import sdc2023_tc as tc

LEAP_S = 18.0
# RINEX-signal hos basen -> signaltype hos telefonen
BASE_SIG = {("G", "C1C"): "GPS_L1_CA", ("G", "C5X"): "GPS_L5_Q", ("G", "C5Q"): "GPS_L5_Q",
            ("E", "C1X"): "GAL_E1_C_P", ("E", "C1C"): "GAL_E1_C_P", ("E", "C5X"): "GAL_E5A_Q", ("E", "C5Q"): "GAL_E5A_Q",
            ("R", "C1C"): "GLO_G1_CA"}
CONST_OF = {"G": 1, "R": 3, "E": 6}  # ConstellationType i device_gnss.csv
WLS_COLS = ["WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]
MAX_SAT_GAP_S = 1.5   # satellittposisjonen interpoleres ikke over storre hull enn dette i telefonens data
SMOOTH_S = 150.0      # glatting av korreksjonen (Suzuki: 151 s for 1 s-data, 11 punkter for 15 s-data)
MAX_AGE_S = 95.0      # storste avstand mellom to baseepoker det interpoleres mellom


def read_rinex3_code(path):
    """Les pseudoavstander fra en RINEX 3-observasjonsfil -> DataFrame(t [unix, UTC], const, svid, signal, P)."""
    types, rows, t = {}, [], None
    with open(path) as f:
        last = None
        for line in f:
            if "SYS / # / OBS TYPES" in line:
                if line[0] != " ":
                    last = line[0]
                    types[last] = []
                types[last] += line[7:60].split()
            if "END OF HEADER" in line:
                break
        for line in f:
            if line[0] == ">":
                p = line.split()
                ts = pd.Timestamp(year=int(p[1]), month=int(p[2]), day=int(p[3]), hour=int(p[4]), minute=int(p[5]))
                t = ts.value / 1e9 + float(p[6]) - LEAP_S  # GPST -> UTC (unix)
                continue
            sys_ = line[0]
            if sys_ not in types or sys_ not in CONST_OF:
                continue
            for k, typ in enumerate(types[sys_]):
                if (sys_, typ) not in BASE_SIG:
                    continue
                txt = line[3 + 16 * k: 3 + 16 * k + 14].strip()
                if txt and float(txt) > 0:
                    rows.append((t, CONST_OF[sys_], int(line[1:3]), BASE_SIG[(sys_, typ)], float(txt)))
    return pd.DataFrame(rows, columns=["t", "const", "svid", "signal", "P"])


def rover_rows(data_dir, S):
    """Radene i device_gnss.csv i samme utvalg og rekkefolge som i tc.prepare_sat() (og dermed S)."""
    cols = list(dict.fromkeys(tc.SAT_COLS + WLS_COLS))
    g = pd.read_csv(os.path.join(data_dir, "device_gnss.csv"), usecols=cols)
    ok = np.isfinite(g[tc.SAT_COLS[8:14]].to_numpy()).all(axis=1) & np.isfinite(g["Cn0DbHz"]) & np.isfinite(g["SvElevationDegrees"])
    t_ms = np.sort(g["utcTimeMillis"].unique())
    g["ep"] = np.searchsorted(t_ms, g["utcTimeMillis"].to_numpy())
    g = g[ok].sort_values("ep", kind="stable").reset_index(drop=True)
    assert len(g) == len(S["prc"]), "radene stemmer ikke med satellitt-cachen"
    return g


def corrections(base, g, r_base):
    """Korreksjon per satellitt og signal ved basens epoker [m]."""
    sv_cols = tc.SAT_COLS[8:11]
    g = g.copy()
    g["t"] = g["utcTimeMillis"].to_numpy() / 1000.0
    rho = np.linalg.norm(g[sv_cols].to_numpy() - g[WLS_COLS].to_numpy(), axis=1)
    g["tt"] = g["t"] - np.where(np.isfinite(rho), rho, 22.0e6) / tc.C_MPS  # sendetidspunkt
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
        ttb = tb - (Pb + clk) / tc.C_MPS  # sendetidspunkt for basens maling (uavhengig av basens klokkefeil)
        i = np.clip(np.searchsorted(tr, ttb), 1, len(tr) - 1)
        ok = (ttb >= tr[0]) & (ttb <= tr[-1]) & ((tr[i] - tr[i - 1]) <= MAX_SAT_GAP_S)
        if not ok.any():
            continue
        ttb, tb, Pb = ttb[ok], tb[ok], Pb[ok]

        def at(col):
            return np.interp(ttb, tr, r[col].to_numpy())

        sv = np.column_stack([at(c) for c in sv_cols])
        rng = np.linalg.norm(sv - r_base, axis=1) + tc.OMGE * (sv[:, 0] * r_base[1] - sv[:, 1] * r_base[0]) / tc.C_MPS
        eps = Pb + at("SvClockBiasMeters") - rng - at("IonosphericDelayMeters") - at("TroposphericDelayMeters")
        out.append(pd.DataFrame(dict(t=tb, const=const, svid=svid, signal=signal, eps=eps)))
    if not out:
        return pd.DataFrame(columns=["t", "const", "svid", "signal", "eps"])
    c = pd.concat(out, ignore_index=True)
    # Basens mottakerforsinkelse per signal (konstant) og basens klokke (felles for alle signaler i en
    # epoke) fjernes. Det som er felles for alle satellittene havner uansett i telefonens klokke.
    c["eps"] -= c.groupby("signal")["eps"].transform("median")
    c["eps"] -= c.groupby("t")["eps"].transform("median")
    c = c[np.abs(c["eps"]) < 30.0].sort_values(["const", "svid", "signal", "t"]).reset_index(drop=True)
    # Glatting per satellitt og signal: korreksjonen endrer seg sakte, basens egen stoy og flerveis gjor det ikke
    dt = np.median(np.diff(np.sort(c["t"].unique()))) if c["t"].nunique() > 1 else 1.0
    n = max(1, int(round(SMOOTH_S / dt)) | 1)
    c["eps"] = c.groupby(["const", "svid", "signal"])["eps"].transform(lambda x: x.rolling(n, center=True, min_periods=1).mean())
    return c


def apply(S, g, corr):
    """Trekk korreksjonen fra de korrigerte pseudoavstandene i S. Malinger uten korreksjon far NaN.
    Returnerer (ny S, maske over malinger med korreksjon)."""
    key = pd.MultiIndex.from_frame(g[["ConstellationType", "Svid", "SignalType"]])
    eps = np.full(len(g), np.nan)
    t_r = g["utcTimeMillis"].to_numpy() / 1000.0
    for k, c in corr.groupby(["const", "svid", "signal"]):
        m = np.asarray(key == k)
        if not m.any() or len(c) < 2:
            continue
        tb, e = c["t"].to_numpy(), c["eps"].to_numpy()
        v = np.interp(t_r[m], tb, e, left=np.nan, right=np.nan)
        i = np.clip(np.searchsorted(tb, t_r[m]), 1, len(tb) - 1)
        v[(tb[i] - tb[i - 1]) > MAX_AGE_S] = np.nan
        eps[m] = v
    S2 = dict(S)
    S2["prc"] = S["prc"] - eps
    return S2, np.isfinite(eps)


# --- Basedata for alle turer (NOAA CORS) ---------------------------------------
BASE_DIR = os.path.join(sdc.REPO, "basestasjon")
CACHE_DIR = os.path.join(sdc.REPO, "sdc2023_cache_dgnss")
CRX2RNX = os.path.join(sdc.REPO, "verktoy", "crx2rnx.exe")  # fra RTKLIB_EX 2.5.1
NOAA = "https://geodesy.noaa.gov/corsdata"
SIGNALS = ["GPS_L1_CA", "GPS_L5_Q", "GAL_E1_C_P", "GAL_E5A_Q", "GLO_G1_CA"]
# RINEX 2: (system, observasjonstype) -> signaltype hos telefonen
BASE_SIG2 = {("G", "C1"): 0, ("G", "C5"): 1, ("E", "C1"): 2, ("E", "C5"): 3, ("R", "C1"): 4}


def station_for(lat_deg):
    """Naermeste stasjon med Galileo og L5: SLAC (San Francisco-bukta) eller VDCY (Los Angeles)."""
    return "vdcy" if lat_deg < 36.0 else "slac"


def _download(url, path):
    import urllib.request
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def station_pos(stn, t_unix):
    """Stasjonens posisjon (ITRF2014, ECEF) pa tidspunktet t_unix: posisjon ved 2010.0 + hastighet.
    Koordinatene i RINEX-hodet er NAD83 og ligger ~1.9 m unna - de kan ikke brukes."""
    path = os.path.join(BASE_DIR, stn, f"{stn}_14.coord.txt")
    if not os.path.exists(path):
        _download(f"{NOAA}/coord/coord_14/{stn}_14.coord.txt", path)
    v = {}
    for line in open(path):
        if "NAD_83" in line:
            break
        for k in ("X", "Y", "Z", "VX", "VY", "VZ"):
            if f"| {k} =" in line.replace("     ", " ").replace("  ", " ") or line.strip("| ").startswith(k + " ="):
                v.setdefault(k, float(line.split("=")[1].split("m")[0]))
    year = 1970.0 + t_unix / (365.25 * 86400.0)
    return np.array([v["X"], v["Y"], v["Z"]]) + np.array([v["VX"], v["VY"], v["VZ"]]) * (year - 2010.0)


def read_rinex2_code(path):
    """Les pseudoavstander (C1, C5) fra en RINEX 2.11-fil -> DataFrame(t [unix, UTC], const, svid, signal, P)."""
    types, rows = [], []
    with open(path) as f:
        for line in f:
            if "# / TYPES OF OBSERV" in line:
                types += line[6:60].split()
            if "END OF HEADER" in line:
                break
        nlin = (len(types) + 4) // 5
        want = {}
        for (sys_, typ), sig in BASE_SIG2.items():
            if typ in types:
                want.setdefault(sys_, []).append((types.index(typ), sig))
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
            t = ts.value / 1e9 + float(line[15:26]) - LEAP_S
            sats = line[32:68].rstrip("\n")
            while len(sats) < 3 * ns:
                sats = sats.ljust(36 * ((len(sats) + 35) // 36)) + f.readline()[32:68].rstrip("\n")
            for k in range(ns):
                sid = sats[3 * k:3 * k + 3]
                txt = "".join(f.readline().rstrip("\n").ljust(80) for _ in range(nlin))
                sys_ = "G" if sid[0] == " " else sid[0]
                for idx, sig in want.get(sys_, ()):
                    val = txt[16 * idx:16 * idx + 14].strip()
                    if val and float(val) > 1e7:
                        rows.append((t, CONST_OF[sys_], int(sid[1:]), SIGNALS[sig], float(val)))
    return pd.DataFrame(rows, columns=["t", "const", "svid", "signal", "P"])


def base_day(stn, day):
    """Basens pseudoavstander for et dogn (pd.Timestamp, GPS-tid). Lastes ned fra NOAA CORS forste gang
    og lagres som en liten fil i basestasjon/<stasjon>/."""
    import gzip
    import subprocess
    d = os.path.join(BASE_DIR, stn)
    name = f"{stn}{day.dayofyear:03d}0.{day.year % 100:02d}"
    pq = os.path.join(d, name + ".pkl")
    if os.path.exists(pq):
        return pd.read_pickle(pq)
    gz = os.path.join(d, name + "d.gz")
    if not os.path.exists(gz):
        _download(f"{NOAA}/rinex/{day.year}/{day.dayofyear:03d}/{stn}/{name}d.gz", gz)
    crx = os.path.join(d, name + "d")
    with gzip.open(gz, "rb") as fi, open(crx, "wb") as fo:
        fo.write(fi.read())
    subprocess.run([CRX2RNX, "-f", crx], check=True, cwd=d)
    df = read_rinex2_code(os.path.join(d, name + "o"))
    df.to_pickle(pq)
    os.remove(crx)
    os.remove(os.path.join(d, name + "o"))
    return df


def base_for_span(stn, t0_unix, t1_unix, margin_s=300.0):
    days = pd.date_range(pd.Timestamp(t0_unix - margin_s + LEAP_S, unit="s").normalize(),
                         pd.Timestamp(t1_unix + margin_s + LEAP_S, unit="s").normalize(), freq="D")
    b = pd.concat([base_day(stn, d) for d in days], ignore_index=True)
    return b[(b["t"] >= t0_unix - margin_s) & (b["t"] <= t1_unix + margin_s)]


def trip_correction(root, trip, phone, P, S):
    """Korreksjon [m] per maling i S (NaN der basen ikke har satellitten). Lagres i sdc2023_cache_dgnss/."""
    path = os.path.join(CACHE_DIR, f"{os.path.basename(os.path.normpath(root))}__{trip}__{phone}.npy")
    if os.path.exists(path):
        return np.load(path)
    g = rover_rows(os.path.join(root, trip, phone), S)
    t0, t1 = g["utcTimeMillis"].iloc[0] / 1000.0, g["utcTimeMillis"].iloc[-1] / 1000.0
    stn = station_for(np.degrees(np.nanmedian(P["r_wls_rad"][:, 0])))
    corr = corrections(base_for_span(stn, t0, t1), g, station_pos(stn, t0))
    S2, _ = apply(S, g, corr)
    eps = S["prc"] - S2["prc"]
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(path, eps)
    return eps


def with_base(root, trip, phone, P, S, keep_uncorrected=False):
    """S med basestasjonskorrigerte pseudoavstander. Malinger uten korreksjon droppes (NaN),
    eller beholdes ukorrigert hvis keep_uncorrected."""
    eps = trip_correction(root, trip, phone, P, S)
    S2 = dict(S)
    S2["prc"] = S["prc"] - (np.nan_to_num(eps) if keep_uncorrected else eps)
    return S2


def main():
    trip, day_dir = "2020-12-10-22-52-us-ca-sjc-c", "2020345"
    r_base = np.array([-2703116.306, -4291766.774, 3854248.069])  # SLAC, ITRF2020
    root = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
    base = read_rinex3_code(os.path.join(sdc.REPO, "rtklib", "base", day_dir, "slac_l1l5.obs"))
    print(f"Base: {base['t'].nunique()} epoker, {len(base)} pseudoavstander")
    for phone in ["pixel5", "pixel4", "pixel4xl", "mi8"]:
        P, S = tc.load_trip(root, trip, phone)
        g = rover_rows(os.path.join(root, trip, phone), S)
        corr = corrections(base, g, r_base)
        S2, has = apply(S, g, corr)
        print(f"\n{phone}: korreksjon for {100 * has.mean():.0f} % av malingene, typisk storrelse {np.nanstd(S['prc'] - S2['prc']):.2f} m")
        for name, Sx in [("tett koblet", S), ("tett koblet + basestasjon", S2)]:
            E = sdc.evaluate(P, tc.run_filter_tc(P, Sx))
            h = E["h_ekf"][np.isfinite(E["h_ekf"])]
            e = E["err_ekf"]
            print(f"  {name:28s} P50={np.percentile(h, 50):5.2f}  P95={np.percentile(h, 95):5.2f}  score={sdc.gsdc_score(h):5.2f} m"
                  f"   snittfeil N {np.nanmean(e[0]):+.2f}  O {np.nanmean(e[1]):+.2f}  ned {np.nanmean(e[2]):+.2f} m")


if __name__ == "__main__":
    main()
