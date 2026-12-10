"""
Lag innsendingsfil til Kaggle (Google Smartphone Decimeter Challenge 2023-2024) med det
tett koblede NavEKF15-filteret (pseudoavstand, Doppler og baerebolgefase per satellitt).

    python sdc2023_ekf/make_submission.py            # lager kaggle/submission.csv fra testturene
    python sdc2023_ekf/make_submission.py --check 16 # samme loype pa 16 treningsturer, scoret mot fasit
    python sdc2023_ekf/make_submission.py --wls      # lager kaggle/submission_wls.csv: ubehandlet WLS som baseline

Kaggle krever en posisjon for HVER GNSS-epoke i hver testtur. Filteret starter forst nar
bilen kjorer, og kan i prinsippet feile underveis, sa hver epoke fylles slik:
  1. tett koblet filter, hvis det har en gyldig posisjon som ikke ligger urimelig langt fra WLS
  2. ellers lost koblet filter, pa samme vilkar
  3. ellers WLS glattet med Doppler-hastigheten (telefonens egen losning, uten utliggere)
"""
import argparse
import glob
import os

# En traad per arbeidsprosess i matriseregningen (se sweep_tc.py). Ma settes for numpy importeres.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sdc2023 as sdc  # noqa: E402
import dgnss
import sdc2023_tc as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023")
OUT = os.path.join(HERE, "kaggle")

# Samme telefon under annet navn i testsettet
PHONE_ALIAS = {"xiaomimi8": "mi8"}
# Telefoner der baerebolgefasen har omvendt fortegn i loggen (Motooka 2026, s. 17-18). Vi har ikke
# kontrollert og rettet dette selv, sa fasen brukes ikke for disse.
# Var {"sm-a505u", "sm-a205u", "sm-a505g"}: fasen har snudd fortegn pa disse. Det rettes na i
# tc.prepare_sat (PHASE_FLIP), og med rettet fase er de bedre enn uten (f.eks. sm-a205u 2.55 mot 3.12 m).
NO_PHASE = set()
MAX_DEV_M = 50.0     # filteret regnes som divergert hvis det ligger lenger unna reservelosningen enn dette ...
DEV_WIN = 31         # ... i median over sa mange sekunder
SMOOTH_WIN = 121     # vindu (s) for medianen av WLS minus integrert Doppler
WLS_OUTLIER_M = 20.0 # WLS-punkter som avviker mer enn dette fra medianen tas ikke med
R_EARTH = 6371008.8


def _dist_m(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * R_EARTH, (lon1 - lon2) * R_EARTH * np.cos(lat2))


def despike(lat, lon, max_dev_m=30.0):
    """Fjern enkeltpunkter som spretter ut og tilbake igjen: et punkt som ligger langt fra midten
    mellom naboene sine, mens naboene selv ligger rimelig i forhold til hverandre, erstattes med
    midtpunktet. (lat, lon i radianer.) Returnerer antall punkter som ble rettet."""
    n_fix = 0
    for k in range(1, len(lat) - 1):
        mid_lat, mid_lon = 0.5 * (lat[k - 1] + lat[k + 1]), 0.5 * (lon[k - 1] + lon[k + 1])
        if (_dist_m(lat[k], lon[k], mid_lat, mid_lon) > max_dev_m
                and _dist_m(lat[k - 1], lon[k - 1], lat[k + 1], lon[k + 1]) < 100.0):
            lat[k], lon[k] = mid_lat, mid_lon
            n_fix += 1
    return n_fix


def solve_trip(a):
    """Los en tur uten a bruke fasit. Returnerer DataFrame(UnixTimeMillis, LatitudeDegrees,
    LongitudeDegrees, kilde) med en rad per GNSS-epoke, + noen nokkeltall."""
    split, trip, phone = a[:3]
    use_base = len(a) > 3 and a[3]
    use_smoother = len(a) > 4 and a[4]
    loose_only = len(a) > 5 and a[5]
    d = os.path.join(DATA, split, trip, phone)
    key = PHONE_ALIAS.get(phone, phone)
    t_ms = np.sort(pd.read_csv(os.path.join(d, "device_gnss.csv"), usecols=["utcTimeMillis"])["utcTimeMillis"].unique())
    P = sdc.prepare(d)
    lag = sdc.DOPPLER_LAG_S.get(key, 0.0)
    if lag != float(P.get("dop_lag_s", 0.0)):  # telefonnavnet i mappen traff ikke tabellen (alias)
        P = sdc.apply_doppler_lag(P, lag)
    S = tc.prepare_sat(d, len(P["t_gnss"]))
    S["phone"] = key
    base_ok = False
    if use_base:  # basestasjonskorreksjon (dgnss.py); malinger uten korreksjon beholdes ukorrigert
        try:
            S = dgnss.with_base(os.path.join(DATA, split), trip, phone, P, S, keep_uncorrected=True)
            base_ok = True
        except Exception:
            pass
    ig, n = P["i_gnss"], len(P["t_gnss"])
    assert len(t_ms) == n

    # 3) Reservelosning: WLS glattet med Doppler-hastigheten. Doppler gir hvor langt bilen har
    #    flyttet seg (noyaktig over korte tidsrom), WLS gir hvor den er (stoyete, og av og til helt
    #    feil - opptil flere mil i korte utbrudd). Forskjellen mellom WLS og integrert Doppler skal
    #    derfor vaere nesten konstant over et par minutter: medianen av den gir en rolig posisjon,
    #    og WLS-punkter som avviker mye fra medianen er utliggere og tas ikke med.
    t = P["t_gnss"]
    r = P["r_wls_rad"]
    lat0, lon0 = np.nanmedian(r[:, 0]), np.nanmedian(r[:, 1])
    pos = np.c_[(r[:, 0] - lat0) * R_EARTH, (r[:, 1] - lon0) * R_EARTH * np.cos(lat0)]  # nord, ost [m]
    v = pd.DataFrame(P["v_dop_ned"][:, :2]).interpolate(limit_direction="both").fillna(0.0).to_numpy()
    dt = np.diff(t, prepend=t[0])[:, None]
    disp = np.cumsum(0.5 * (v + np.vstack((v[:1], v[:-1]))) * dt, axis=0)  # integrert Doppler
    off = pd.DataFrame(pos - disp)
    off[~(np.isfinite(P["rB"][0, ig]) & np.isfinite(r[:, 0]))] = np.nan  # hull og grove utliggere (sdc2023.prepare)
    for _ in range(2):
        med = off.rolling(SMOOTH_WIN, center=True, min_periods=5).median()
        off[np.hypot(*(off - med).to_numpy().T) > WLS_OUTLIER_M] = np.nan
    med = off.rolling(SMOOTH_WIN, center=True, min_periods=5).median().interpolate(limit_direction="both").to_numpy()
    fb = disp + med
    wls = np.c_[lat0 + fb[:, 0] / R_EARTH, lon0 + fb[:, 1] / (R_EARTH * np.cos(lat0))]

    lat, lon = wls[:, 0].copy(), wls[:, 1].copy()
    src = np.full(n, "wls", dtype=object)

    def use(est, label):
        r_f = est["rEst"][:, ig]
        fin = np.isfinite(r_f[0])
        # Forkast filteret bare der det ligger langt fra reservelosningen over LANG tid (da har det
        # divergert). Korte avvik er oftere WLS som tar feil enn filteret.
        dev = pd.Series(np.where(fin, _dist_m(r_f[0], r_f[1], wls[:, 0], wls[:, 1]), np.nan))
        good = fin & ~(dev.rolling(DEV_WIN, center=True, min_periods=5).median().to_numpy() > MAX_DEV_M)
        lat[good], lon[good] = r_f[0, good], r_f[1, good]
        src[good] = label
        return good

    try:  # 2) lost koblet
        use(sdc.run_filter(P), "lost")
    except Exception:
        pass
    try:  # 1) tett koblet (skriver over der det er gyldig)
        if loose_only:
            raise RuntimeError("bare lost koblet (--loose)")
        prm = dict(usePhase=False) if key in NO_PHASE else None
        if use_smoother:  # forover + bakover, slatt sammen; andre runde siles mot den glattede losningen
            est = tc.run_smoother_tc(P, S, prm, n_pass=int(tc._params(S, prm)[0]["nPass"]))
        else:
            est = tc.run_filter_tc(P, S, prm)
        use(est, "tett")
    except Exception:
        pass
    regular = np.r_[False, np.diff(t_ms) < 1500] & np.r_[np.diff(t_ms) < 1500, False]  # ikke over hull i dataene
    la2, lo2 = lat.copy(), lon.copy()
    despike(la2, lo2)
    lat, lon = np.where(regular, la2, lat), np.where(regular, lo2, lon)
    df = pd.DataFrame(dict(tripId=f"{trip}/{phone}", UnixTimeMillis=t_ms,
                           LatitudeDegrees=np.degrees(lat), LongitudeDegrees=np.degrees(lon), kilde=src))
    return df, dict(tripId=f"{trip}/{phone}", n=n, start_ep=int(P["start_ep"]), base=base_ok,
                    tett=float((src == "tett").mean()), lost=float((src == "lost").mean()), wls=float((src == "wls").mean()),
                    wls_lat=np.degrees(P["r_wls_rad"][:, 0]), wls_lon=np.degrees(P["r_wls_rad"][:, 1]))


def wls_trip(a):
    """Telefonens egen WLS-posisjon per epoke, helt ubehandlet (baseline). Bare epoker uten
    WLS-posisjon fylles, ved interpolasjon, siden Kaggle krever en verdi i hver rad."""
    import insgnss_tools.BasicKinematics as bk
    split, trip, phone = a
    cols = ["utcTimeMillis", "WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]
    g = pd.read_csv(os.path.join(DATA, split, trip, phone, "device_gnss.csv"), usecols=cols).groupby("utcTimeMillis").first()
    lla = np.array([bk.E2D(x) if np.isfinite(x).all() else [np.nan] * 3 for x in g.to_numpy()])
    df = pd.DataFrame(dict(tripId=f"{trip}/{phone}", UnixTimeMillis=g.index.to_numpy(),
                           LatitudeDegrees=np.degrees(lla[:, 0]), LongitudeDegrees=np.degrees(lla[:, 1])))
    n_missing = int(df["LatitudeDegrees"].isna().sum())
    df[["LatitudeDegrees", "LongitudeDegrees"]] = df[["LatitudeDegrees", "LongitudeDegrees"]].interpolate(limit_direction="both")
    return df, n_missing


def score_m(lat, lon, gt_lat, gt_lon):
    h = _dist_m(np.radians(lat), np.radians(lon), np.radians(gt_lat), np.radians(gt_lon))
    h = h[np.isfinite(h)]
    return np.percentile(h, 50), np.percentile(h, 95), (np.percentile(h, 50) + np.percentile(h, 95)) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--check", type=int, default=0, help="kjor pa N treningsturer og scor mot fasit i stedet for a lage innsending")
    ap.add_argument("--wls", action="store_true", help="lag kaggle/submission_wls.csv med ubehandlet WLS (baseline)")
    ap.add_argument("--base", action="store_true", help="bruk basestasjonskorreksjon (laster ned basedata fra NOAA forste gang)")
    ap.add_argument("--smoother", action="store_true", help="tett koblet filter forover og bakover, slatt sammen (tc.run_smoother_tc)")
    ap.add_argument("--loose", action="store_true", help="bare lost koblet filter (WLS + Doppler), uten tett koblet - til sammenligning")
    ap.add_argument("--name", default="submission", help="filnavn uten .csv, f.eks. submission_klokke (overskriver ikke submission.csv)")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "logg"), exist_ok=True)

    if args.wls:
        sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
        jobs = [("test",) + tuple(t.split("/")) for t in sample["tripId"].unique()]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(wls_trip, jobs))
        out = sample[["tripId", "UnixTimeMillis"]].merge(pd.concat([r[0] for r in res], ignore_index=True), on=["tripId", "UnixTimeMillis"], how="left")
        assert len(out) == len(sample) and out["LatitudeDegrees"].notna().all()
        path = os.path.join(OUT, "submission_wls.csv")
        out.to_csv(path, index=False, float_format="%.8f")
        print(f"WLS-baseline: {path}  ({len(out)} rader, {out.tripId.nunique()} turer, {sum(r[1] for r in res)} epoker uten WLS fylt ved interpolasjon)")
        return

    if args.check:
        runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))]
        runs = runs[::max(1, len(runs) // args.check)][:args.check]
        jobs = [("train", t, p) for t, p in runs]
    else:
        sample = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
        jobs = [("test",) + tuple(t.split("/")) for t in sample["tripId"].unique()]

    if args.base:
        # Hent basedata en tur av gangen forst, sa ikke flere prosesser laster ned samme fil samtidig
        seen = set()
        for split, trip, phone in jobs:
            if trip in seen:
                continue
            seen.add(trip)
            g = pd.read_csv(os.path.join(DATA, split, trip, phone, "device_gnss.csv"), usecols=["utcTimeMillis", "WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"])
            xyz = g.iloc[:, 1:].dropna().median().to_numpy()
            stn = dgnss.station_for(np.degrees(np.arcsin(xyz[2] / np.linalg.norm(xyz))))
            try:
                dgnss.base_for_span(stn, g["utcTimeMillis"].iloc[0] / 1000.0, g["utcTimeMillis"].iloc[-1] / 1000.0)
            except Exception as e:
                print(f"basedata mangler for {trip} ({stn}): {e!r}", flush=True)
    jobs = [j + (args.base, args.smoother, args.loose) for j in jobs]

    parts, rows = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (df, info) in enumerate(ex.map(solve_trip, jobs), 1):
            parts.append(df)
            line = f"[{k}/{len(jobs)}] {info['tripId']:48s} {'base' if info['base'] else '    '} tett {100 * info['tett']:5.1f} %  lost {100 * info['lost']:4.1f} %  WLS {100 * info['wls']:4.1f} %"
            if args.check:
                trip, phone = info["tripId"].split("/")
                gt = pd.read_csv(os.path.join(DATA, "train", trip, phone, "ground_truth.csv")).drop_duplicates("UnixTimeMillis")
                m = df.merge(gt[["UnixTimeMillis", "LatitudeDegrees", "LongitudeDegrees"]], on="UnixTimeMillis", suffixes=("", "_gt"))
                s = score_m(m.LatitudeDegrees, m.LongitudeDegrees, m.LatitudeDegrees_gt, m.LongitudeDegrees_gt)
                w = pd.DataFrame(dict(UnixTimeMillis=df.UnixTimeMillis, la=info["wls_lat"], lo=info["wls_lon"])).merge(
                    gt[["UnixTimeMillis", "LatitudeDegrees", "LongitudeDegrees"]], on="UnixTimeMillis")
                sw = score_m(w.la, w.lo, w.LatitudeDegrees, w.LongitudeDegrees)
                rows.append(dict(tripId=info["tripId"], score=s[2], p50=s[0], p95=s[1], score_wls=sw[2]))
                line += f"  | score {s[2]:5.2f} m (WLS {sw[2]:5.2f})"
            print(line, flush=True)

    if args.check:
        r = pd.DataFrame(rows)
        print(f"\nKontroll pa {len(r)} treningsturer, HELE turen (ogsa for bilen kjorer), slik Kaggle regner:")
        print(f"  snitt av score per tur:  innsending {r.score.mean():.3f} m   |   WLS {r.score_wls.mean():.3f} m")
        print(f"  median av score per tur: innsending {r.score.median():.3f} m   |   WLS {r.score_wls.median():.3f} m")
        r.to_csv(os.path.join(OUT, "logg", "kontroll_trening.csv"), index=False)
        return

    sub = pd.concat(parts, ignore_index=True)
    out = sample[["tripId", "UnixTimeMillis"]].merge(sub, on=["tripId", "UnixTimeMillis"], how="left")
    missing = int(out["LatitudeDegrees"].isna().sum())
    assert len(out) == len(sample) and missing == 0, f"{missing} rader mangler posisjon"
    path = os.path.join(OUT, args.name + ".csv")
    out[["tripId", "UnixTimeMillis", "LatitudeDegrees", "LongitudeDegrees"]].to_csv(path, index=False, float_format="%.8f")
    out.groupby("tripId")["kilde"].value_counts(normalize=True).unstack(fill_value=0).round(3).to_csv(os.path.join(OUT, "logg", f"kilde_per_tur_{args.name}.csv"))  # hjelpefil, ikke til Kaggle
    print(f"\nInnsendingsfil: {path}  ({len(out)} rader, {out.tripId.nunique()} turer)")
    print("Andel epoker per kilde:", out["kilde"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
