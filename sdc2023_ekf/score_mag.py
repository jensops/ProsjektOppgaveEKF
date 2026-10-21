"""
Forsok: magnetometer som ekstra maling i det lost koblede NavEKF15-filteret, slik nav_ekf15_mag
i NorthStarUAS/insgnss_tools gjor det (src/nav_eigen/ekf15_mag_eigen.cpp): den malte feltretningen
(normalisert, kroppsramme) sammenlignes med den ideelle feltretningen (IGRF) rotert inn i
kroppsrammen, og avviket korrigerer orienteringen. Oppdateringen gjores ved hver GNSS-epoke.

    python sdc2023_ekf/score_mag.py            # hver 3. cachede treningstur
    python sdc2023_ekf/score_mag.py --step 1   # alle

Varianter:
  uten          lost koblet filter som for (sdc.run_filter)
  mag ra        UncalMag minus Androids egen bias, sig_mag = 0.3 (standardverdien i nav_ekf15_mag)
  mag kal       som over, men med forskyvning og skala per tur tilpasset mot orienteringen fra
                kjoringen uten magnetometer (beste tilfelle: kalibreringen har sett hele turen)
  mag kal 0.1   kalibrert, sig_mag = 0.1 (stoler mer pa magnetometeret)

Resultat: score_mag.csv (en rad per tur og variant). Krever pakken ppigrf (ideelt magnetfelt).
"""
import argparse
import datetime
import glob
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import ppigrf  # noqa: E402

import sdc2023 as sdc  # noqa: E402
from insgnss_tools.NavEKF15 import NavEKF15  # noqa: E402
import insgnss_tools.BasicKinematics as bk  # noqa: E402

ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
I15 = np.identity(15)
VARIANTS = [("mag ra", False, 0.3), ("mag kal", True, 0.3), ("mag kal 0.1", True, 0.1)]


def unit(v):
    return v / np.linalg.norm(v)


def load_mag(trip, phone, P):
    """Magnetometeret [uT] i samme FRD-ramme som IMU-en i P, interpolert til GNSS-epokene: (3, N).
    Returnerer ogsa tidsaksens nullpunkt (Unix-tid), som mangler i eldre cache-filer."""
    imu = pd.read_csv(os.path.join(ROOT, trip, phone, "device_imu.csv"))
    _, a_raw = sdc._imu_stream(imu, "UncalAccel")
    t_mag, m_raw = sdc._imu_stream(imu, "UncalMag")
    if m_raw.shape[1] < 100:
        return None, None
    t0 = pd.read_csv(os.path.join(ROOT, trip, phone, "device_gnss.csv"), usecols=["utcTimeMillis"])["utcTimeMillis"].min() / 1000.0
    # Samme rotasjon som i sdc.prepare(): nivellering + yaw mot kjoreretningen
    R_level = sdc._rotation_aligning(a_raw.mean(axis=1), np.array([0.0, 0.0, -sdc.g_mps2]))
    c, s = np.cos(float(P["psi"])), np.sin(float(P["psi"]))
    R_frd = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ R_level
    m = R_frd @ m_raw
    return np.array([np.interp(P["t_gnss"], t_mag - t0, m[k], left=np.nan, right=np.nan) for k in range(3)]), t0


def ideal_field_ned(P, t0_unix_s):
    """Ideell feltretning (enhetsvektor, NED) fra IGRF midt i turen."""
    lla = P["r_wls_rad"][len(P["r_wls_rad"]) // 2]
    date = datetime.datetime.fromtimestamp(t0_unix_s, datetime.timezone.utc).replace(tzinfo=None)
    Be, Bn, Bu = ppigrf.igrf(lla[1] * sdc.r2d, lla[0] * sdc.r2d, lla[2] / 1000.0, date)
    return unit(np.array([Bn.item(), Be.item(), -Bu.item()]))


def mag_update(nav, m_B, mag_ned, sig):
    """Magnetometer-oppdateringen fra nav_ekf15_mag, gjort som en egen oppdatering etter GPS-oppdateringen."""
    def predicted(q):
        return unit(bk.Quat2DCM(q) @ mag_ned)

    h0 = predicted(nav.qEst_BL)
    # H numerisk mot filterets egen orienteringskorreksjon (ApplyCorrection: q <- q * [1, dx])
    H = np.zeros((3, 15))
    eps = 1e-6
    for j in range(3):
        dq = np.array([1.0, 0.0, 0.0, 0.0])
        dq[1 + j] = eps
        H[:, 6 + j] = (predicted(bk.QuatMult(nav.qEst_BL, dq)) - h0) / eps
    y = unit(m_B) - h0
    R = sig**2 * np.identity(3)
    K = nav.P @ H.T @ np.linalg.inv(H @ nav.P @ H.T + R)
    I_KH = I15 - K @ H
    nav.P = I_KH @ nav.P @ I_KH.T + K @ R @ K.T
    nav.ApplyCorrection(K @ y)
    nav.qEst_BL = nav.qEst_BL / np.linalg.norm(nav.qEst_BL)


def run_filter_mag(P, mag_ep, mag_ned, sig):
    """Som sdc.run_filter(), med magnetometer-oppdatering ved GNSS-epokene."""
    p = dict(sdc.DEFAULT_PARAMS)
    t_all, wB, aB, rB, vB, zuptB = P["t_all"], P["wB"], P["aB"], P["rB"], P["vB"], P.get("zuptB")
    n = len(t_all)
    start_idx = P["i_gnss"][P["start_ep"]]
    t_start = P["t_gnss"][P["start_ep"]]
    mag_all = np.full((3, n), np.nan)
    mag_all[:, P["i_gnss"]] = mag_ep

    nav = NavEKF15()
    for k, v in p.items():
        setattr(nav, k, v)
    nav.Configure()
    near = (t_all >= t_start - 1.0) & (t_all <= t_start + 1.0)
    nav.Initialize(wB[:, near].mean(axis=1), aB[:, near].mean(axis=1), rB[:, start_idx].copy(), vB[:, start_idx].copy())

    vEst, sEst, rEst = (np.full((3, n), np.nan) for _ in range(3))
    for i in range(start_idx, n):
        measUpdt = np.isfinite(rB[0, i]) and np.isfinite(vB[0, i])
        RMeas = None
        if measUpdt and zuptB is not None and zuptB[i]:
            RMeas = nav.R.copy()
            RMeas[3:6, 3:6] = sdc.ZUPT_V_NOISE_MPS**2 * np.eye(3)
        try:
            nav.Update(measUpdt, wB[:, i], aB[:, i], rB[:, i], vB[:, i], t_all[i] - t_all[i - 1], RMeas)
            if measUpdt and np.isfinite(mag_all[0, i]):
                mag_update(nav, mag_all[:, i], mag_ned, sig)
        except np.linalg.LinAlgError:
            break
        vEst[:, i], rEst[:, i] = nav.vEst_L_mps, nav.rEst_D_rrm
        sEst[:, i] = bk.Quat2Euler(nav.qEst_BL)
        if not np.isfinite(rEst[0, i]):
            break
    return dict(vEst=vEst, sEst=sEst, rEst=rEst, t_start=t_start, end_idx=n)


def calibrate(P, est, mag_ep, mag_ned):
    """Forskyvning b og skala s slik at m ~ s * C_L2B * mag_ned + b, mot orienteringen fra kjoringen uten
    magnetometer, pa epoker der bilen kjorer (kursen er da godt bestemt av GNSS). Returnerer kalibrert
    maling og median vinkelavvik [grader] mellom kalibrert maling og forventet retning."""
    ig = P["i_gnss"]
    speed = np.hypot(P["v_dop_ned"][:, 0], P["v_dop_ned"][:, 1])
    ok = np.isfinite(mag_ep[0]) & np.isfinite(est["sEst"][0, ig]) & (speed > 3.0)
    pred = np.array([bk.TransL2B(est["sEst"][:, i]) @ mag_ned for i in ig[ok]])  # (n, 3)
    A = np.zeros((3 * len(pred), 4))
    A[:, 0] = pred.ravel()
    for k in range(3):
        A[k::3, 1 + k] = 1.0
    x = np.linalg.lstsq(A, mag_ep[:, ok].T.ravel(), rcond=None)[0]
    cal = (mag_ep - x[1:4, None]) / x[0]
    cosang = np.sum(cal[:, ok].T / np.linalg.norm(cal[:, ok].T, axis=1, keepdims=True) * pred, axis=1)
    return cal, float(np.median(np.arccos(np.clip(cosang, -1, 1))) * sdc.r2d)


def heading_error_deg(P, est, E):
    """Median absolutt kursfeil mot fasit [grader], der fasitfarten er over 3 m/s."""
    filled = np.isfinite(est["sEst"][2])
    psi = np.interp(E["tg"], P["t_all"][filled], np.unwrap(est["sEst"][2, filled]))
    v = E["v_ref"]
    go = np.hypot(v[:, 0], v[:, 1]) > 3.0
    d = psi[go] - np.arctan2(v[go, 1], v[go, 0])
    return float(np.median(np.abs((d + np.pi) % (2 * np.pi) - np.pi)) * sdc.r2d)


def one(job):
    trip, phone = job
    P = sdc.load_cached(os.path.join(sdc.REPO, "sdc2023_cache", f"{trip}__{phone}.npz"))
    mag_ep, t0 = load_mag(trip, phone, P)
    if mag_ep is None:
        return []
    mag_ned = ideal_field_ned(P, t0)
    est0 = sdc.run_filter(P)
    E0 = sdc.evaluate(P, est0)
    cal, cal_err = calibrate(P, est0, mag_ep, mag_ned)
    rows = [dict(trip=trip, phone=phone, variant="uten", score=E0["score_ekf"], kurs_deg=heading_error_deg(P, est0, E0),
                 wls=E0["score_wls"], kal_avvik_deg=cal_err)]
    for name, use_cal, sig in VARIANTS:
        est = run_filter_mag(P, cal if use_cal else mag_ep, mag_ned, sig)
        E = sdc.evaluate(P, est)
        rows.append(dict(trip=trip, phone=phone, variant=name, score=E["score_ekf"], kurs_deg=heading_error_deg(P, est, E),
                         wls=E0["score_wls"], kal_avvik_deg=cal_err))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3, help="bruk hver N-te tur")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))][::args.step]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(one, runs)):
            rows += r
            if r:
                print(f"[{k + 1}/{len(runs)}] {r[0]['trip']}/{r[0]['phone']:12s} " + "  ".join(f"{x['variant']} {x['score']:.2f}" for x in r), flush=True)
            else:
                print(f"[{k + 1}/{len(runs)}] {'/'.join(runs[k])}: ingen magnetometerdata", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_mag.csv"), index=False)
    base = df[df.variant == "uten"].set_index(["trip", "phone"])["score"]
    print(f"\n{df.groupby(['trip', 'phone']).ngroups} turer. Median vinkelavvik etter kalibrering: {df[df.variant == 'uten'].kal_avvik_deg.median():.1f} grader")
    print(f"{'variant':14s} {'snitt':>6s} {'median':>6s} {'kursfeil':>8s} {'bedre':>5s} {'verre':>5s}")
    for name in ["uten"] + [v[0] for v in VARIANTS]:
        d = df[df.variant == name].set_index(["trip", "phone"])
        diff = d["score"] - base
        print(f"{name:14s} {d.score.mean():6.2f} {d.score.median():6.2f} {d.kurs_deg.median():8.1f} {(diff < -0.02).sum():5d} {(diff > 0.02).sum():5d}")
