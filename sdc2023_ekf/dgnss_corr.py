"""
Differensiell korreksjon av pseudoavstandene mot en basestasjon (DGNSS), etter
Suzuki (Sensors 2023, vinneren av GSDC 2022): en fast stasjon med kjent posisjon
maler de samme satellittene, og avviket mellom malt og geometrisk avstand der er
feilen i satellittbane, satellittklokke og atmosfaere - som er nesten lik hos
telefonen noen mil unna. Trekkes dette fra telefonens malinger, forsvinner de
langsomme skjevhetene som Googles modellkorreksjoner (ionosfaere/troposfaere)
lar ligge igjen.

Krever bare basestasjonens RINEX-observasjoner (ingen navigasjonsmeldinger):
satellittposisjon og -klokke hentes fra telefonens device_gnss.csv.

Eksperiment pa en tur der basedata er lastet ned (rtklib/base/):
    python sdc2023_ekf/dgnss_corr.py
"""
import os

import numpy as np
import pandas as pd

import sdc2023 as sdc
import sdc2023_tc as tc

GPS_UNIX_S = 315964800.0
LEAP_S = 18.0
# RINEX-signal hos basen -> signaltype hos telefonen
BASE_SIG = {("G", "C1C"): "GPS_L1_CA", ("G", "C5X"): "GPS_L5_Q", ("G", "C5Q"): "GPS_L5_Q",
            ("E", "C1X"): "GAL_E1_C_P", ("E", "C1C"): "GAL_E1_C_P", ("E", "C5X"): "GAL_E5A_Q", ("E", "C5Q"): "GAL_E5A_Q",
            ("R", "C1C"): "GLO_G1_CA"}
CONST_OF = {"G": 1, "R": 3, "E": 6}  # ConstellationType i device_gnss.csv


def read_rinex3_code(path):
    """Les pseudoavstander fra en RINEX 3-observasjonsfil -> DataFrame(t_unix, const, svid, signal, P)."""
    types, rows, t = {}, [], None
    with open(path) as f:
        for line in f:
            if "SYS / # / OBS TYPES" in line:
                types[line[0]] = line[7:60].split()
            if "END OF HEADER" in line:
                break
        for line in f:
            if line[0] == ">":
                p = line.split()
                ts = pd.Timestamp(year=int(p[1]), month=int(p[2]), day=int(p[3]), hour=int(p[4]), minute=int(p[5]))
                t = ts.value / 1e9 + float(p[6]) - LEAP_S  # GPST -> UTC (unix)
                continue
            sys_ = line[0]
            if sys_ not in types:
                continue
            for k, typ in enumerate(types[sys_]):
                if (sys_, typ) not in BASE_SIG:
                    continue
                txt = line[3 + 16 * k: 3 + 16 * k + 14].strip()
                if txt and float(txt) > 0:
                    rows.append((t, CONST_OF[sys_], int(line[1:3]), BASE_SIG[(sys_, typ)], float(txt)))
    return pd.DataFrame(rows, columns=["t", "const", "svid", "signal", "P"])


def corrections(base, rover, r_base):
    """Korreksjon per satellitt og signal ved basens epoker: malt minus geometrisk avstand
    (+ satellittklokke). Satellittposisjon og -klokke interpoleres fra telefonens data."""
    out = []
    for (const, svid), b in base.groupby(["const", "svid"]):
        r = rover[(rover["ConstellationType"] == const) & (rover["Svid"] == svid)].drop_duplicates("utcTimeMillis")
        if len(r) < 2:
            continue
        tr = r["utcTimeMillis"].to_numpy() / 1000.0
        inside = (b["t"] >= tr[0]) & (b["t"] <= tr[-1])
        b = b[inside]
        if b.empty:
            continue
        tb = b["t"].to_numpy()
        # ikke interpoler over hull i telefonens sporing av satellitten
        gap = np.interp(tb, tr[:-1], np.diff(tr)) > 5.0 if len(tr) > 2 else np.zeros(len(tb), bool)
        sv = np.column_stack([np.interp(tb, tr, r[c].to_numpy()) for c in tc.SAT_COLS[8:11]])
        clk = np.interp(tb, tr, r["SvClockBiasMeters"].to_numpy())
        d = sv - r_base
        rng = np.linalg.norm(d, axis=1) + tc.OMGE * (sv[:, 0] * r_base[1] - sv[:, 1] * r_base[0]) / tc.C_MPS
        eps = b["P"].to_numpy() + clk - rng
        out.append(pd.DataFrame(dict(t=tb, const=const, svid=svid, signal=b["signal"].to_numpy(), eps=eps))[~gap])
    c = pd.concat(out, ignore_index=True)
    # Basens klokke (felles for alle satellitter pa samme signal) fjernes - den er uansett ukjent
    c["eps"] -= c.groupby(["t", "signal"])["eps"].transform("median")
    return c


def apply(S, rover, corr, t0_unix, t_gnss, max_age_s=31.0):
    """Erstatt den korrigerte pseudoavstanden i S med en differensielt korrigert:
    ra pseudoavstand + satellittklokke - korreksjon fra basen (ingen modellverdier for atmosfaeren).
    Malinger uten korreksjon far NaN (brukes da ikke)."""
    key = rover.set_index(["ConstellationType", "Svid", "SignalType"]).index
    eps = np.full(len(rover), np.nan)
    t_r = rover["utcTimeMillis"].to_numpy() / 1000.0
    for (const, svid, sig), c in corr.groupby(["const", "svid", "signal"]):
        m = np.asarray(key == (const, svid, sig))
        if not m.any() or len(c) < 2:
            continue
        tb, e = c["t"].to_numpy(), c["eps"].to_numpy()
        v = np.interp(t_r[m], tb, e, left=np.nan, right=np.nan)
        # avstand til naermeste baseepoke pa hver side
        i = np.clip(np.searchsorted(tb, t_r[m]), 1, len(tb) - 1)
        v[(tb[i] - tb[i - 1]) > max_age_s] = np.nan
        eps[m] = v
    S2 = dict(S)
    S2["prc"] = (rover["RawPseudorangeMeters"] + rover["SvClockBiasMeters"]).to_numpy() - eps
    return S2, np.isfinite(eps)


def main():
    trip, day_dir = "2020-12-10-22-52-us-ca-sjc-c", "2020345"
    r_base = np.array([-2703116.306, -4291766.774, 3854248.069])  # SLAC, ITRF2020 (ikke NAD83 fra RINEX-hodet)
    root = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
    base = read_rinex3_code(os.path.join(sdc.REPO, "rtklib", "base", day_dir, "slac_l1l5.obs"))
    print(f"Base: {base['t'].nunique()} epoker, {len(base)} pseudoavstander")
    for phone in ["pixel5", "pixel4", "mi8"]:
        P, S = tc.load_trip(root, trip, phone)
        cols = list(dict.fromkeys(tc.SAT_COLS + ["Svid", "ConstellationType"]))
        g = pd.read_csv(os.path.join(root, trip, phone, "device_gnss.csv"), usecols=cols)
        # samme utvalg og rekkefolge som i prepare_sat()
        ok = np.isfinite(g[tc.SAT_COLS[8:14]].to_numpy()).all(axis=1) & np.isfinite(g["Cn0DbHz"]) & np.isfinite(g["SvElevationDegrees"])
        t_ms = np.sort(g["utcTimeMillis"].unique())
        g["ep"] = np.searchsorted(t_ms, g["utcTimeMillis"].to_numpy())
        g = g[ok].sort_values("ep", kind="stable").reset_index(drop=True)
        assert len(g) == len(S["prc"])
        corr = corrections(base, g, r_base)
        S2, has = apply(S, g, corr, None, None)
        E0 = sdc.evaluate(P, sdc.run_filter(P))
        rows = [("WLS", E0["h_wls"]), ("lost koblet", E0["h_ekf"])]
        rows.append(("tett koblet", sdc.evaluate(P, tc.run_filter_tc(P, S))["h_ekf"]))
        rows.append(("tett koblet + DGNSS", sdc.evaluate(P, tc.run_filter_tc(P, S2))["h_ekf"]))
        # uten GLONASS (frekvensavhengige skjevheter mellom mottakere korrigeres ikke av basen)
        S3 = dict(S2)
        glo = np.array([str(s).startswith("GLO") for s in S["sig_names"]])[S["sig"]]
        S3["prc"] = np.where(glo, np.nan, S2["prc"])
        rows.append(("tett koblet + DGNSS, uten GLO", sdc.evaluate(P, tc.run_filter_tc(P, S3))["h_ekf"]))
        print(f"\n{phone}: korreksjon funnet for {100 * has.mean():.0f} % av malingene")
        for name, h in rows:
            h = h[np.isfinite(h)]
            print(f"  {name:32s} P50={np.percentile(h, 50):5.2f}  P95={np.percentile(h, 95):5.2f}  score={sdc.gsdc_score(h):5.2f} m")


if __name__ == "__main__":
    main()
