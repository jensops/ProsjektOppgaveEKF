"""
Felles funksjoner for SDC2023-testene: innlasting/forbehandling av en tur,
filterkjoring og evaluering mot fasit. Brukes av de andre skriptene i denne mappen.
"""
import os
import sys

import numpy as np
import pandas as pd

# Mappen over denne inneholder pakken insgnss_tools.
KODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if KODE not in sys.path:
    sys.path.append(KODE)
# REPO er mappen med datasettet (smartphone-decimeter-2023/, sdc2023_cache*/, basestasjon/, verktoy/):
# samme mappe som koden hvis datasettet ligger der, ellers mappen over (final/ ligger inne i repoet).
REPO = KODE if os.path.isdir(os.path.join(KODE, "smartphone-decimeter-2023")) else os.path.dirname(KODE)

from insgnss_tools.NavEKF15 import NavEKF15
import insgnss_tools.BasicKinematics as bk

d2r = np.pi / 180.0
r2d = 1.0 / d2r
g_mps2 = 9.80665

# Filteret starter forst nar bilen kjorer (heading initialiseres fra GPS-farten).
MIN_START_SPEED_MPS = 3.0
# Sekunder etter start som droppes fra evalueringen (konvergens).
T_SKIP_S = 10.0
# Standard malestoy (1 sigma) for GPS-malingen inn i filteret.
# measGateChi2: se kommentar i NavEKF15.__init__ - andre forsvarslinje mot darlige
# GPS-malinger (den forste er _reject_wls_position_outliers() i prepare(), som
# fanger de groveste utliggerne for de i det hele tatt nar filteret).
DEFAULT_PARAMS = dict(rNoiseSigma_NE_m=5.0, rNoiseSigma_D_m=10.0,
                      vNoiseSigma_NE_mps=0.3, vNoiseSigma_D_mps=0.5,
                      measGateChi2=40.0)
# Malestoy (1 sigma) for den idealiserte v=0-malingen under ZUPT (se prepare()) -
# mye strammere enn normal GPS-hastighetsstoy, siden vi her tvinger en antakelse
# (bilen star stille) istedenfor a stole pa en faktisk maling.
ZUPT_V_NOISE_MPS = 0.05

# Tidsforsinkelse i doppler-hastigheten per telefonmodell [s]: malingen stemplet t
# gjelder egentlig tidspunktet t + lag. Malt mot fasit pa treningsturene (krysskorrelasjon
# mellom doppler-hastighet og fasit-hastighet): mi8 ligger konsekvent pa -0.18..-0.32 s
# over 9 turer (hastigheten er ~et kvart sekund "gammel"), mens Pixel-telefonene ligger pa
# ca. +0.05 s. Ukorrigert gir dette opptil ~0.75 m/s feil i hastighetsmalingen ved hard
# bremsing, og filteret tror pa den. Korreksjonen ga median GSDC-score 3.61 -> 2.64 m for mi8.
# (sm-s908b/samsungs22ultra/sm-a217m maler ogsa -0.11..-0.16 s, men korreksjon ga ingen
# tydelig gevinst pa de fa turene vi har - derfor ikke med her.)
DOPPLER_LAG_S = {"mi8": -0.25}

GNSS_COLS = [
    "utcTimeMillis", "Cn0DbHz", "PseudorangeRateMetersPerSecond",
    "PseudorangeRateUncertaintyMetersPerSecond", "SvClockDriftMetersPerSecond",
    "SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters",
    "SvVelocityXEcefMetersPerSecond", "SvVelocityYEcefMetersPerSecond", "SvVelocityZEcefMetersPerSecond",
    "WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters",
]


# --- Forbehandling ------------------------------------------------------------
def _imu_stream(imu, kind):
    d = imu[imu["MessageType"] == kind].sort_values("utcTimeMillis").drop_duplicates("utcTimeMillis")
    d = d.dropna(subset=["MeasurementX", "MeasurementY", "MeasurementZ"])
    x = d[["MeasurementX", "MeasurementY", "MeasurementZ"]].to_numpy() - d[["BiasX", "BiasY", "BiasZ"]].fillna(0).to_numpy()
    return d["utcTimeMillis"].to_numpy() / 1000.0, x.T


def _doppler_velocity_ecef(e, r_rx):
    """Mottakerhastighet (ECEF) fra pseudorange-rate: y - u.v_sv = -u.v_rx + klokkedrift."""
    sv_pos = e[["SvPositionXEcefMeters", "SvPositionYEcefMeters", "SvPositionZEcefMeters"]].to_numpy()
    sv_vel = e[["SvVelocityXEcefMetersPerSecond", "SvVelocityYEcefMetersPerSecond", "SvVelocityZEcefMetersPerSecond"]].to_numpy()
    y = e["PseudorangeRateMetersPerSecond"].to_numpy() + e["SvClockDriftMetersPerSecond"].to_numpy()
    ok = (np.isfinite(sv_pos).all(1) & np.isfinite(sv_vel).all(1) & np.isfinite(y)
          & (e["Cn0DbHz"].to_numpy() >= 20)
          & (e["PseudorangeRateUncertaintyMetersPerSecond"].to_numpy() < 1.0))
    if ok.sum() < 6:
        return None
    los = sv_pos[ok] - r_rx
    u = los / np.linalg.norm(los, axis=1, keepdims=True)
    yy = y[ok] - np.sum(u * sv_vel[ok], axis=1)
    A = np.c_[-u, np.ones(len(u))]
    for _ in range(2):  # en runde med utkastelse av uteliggere
        x = np.linalg.lstsq(A, yy, rcond=None)[0]
        res = yy - A @ x
        keep = np.abs(res) < max(3 * 1.4826 * np.median(np.abs(res)), 0.3)
        if keep.all() or keep.sum() < 6:
            break
        A, yy = A[keep], yy[keep]
    return x[:3]


def _reject_wls_position_outliers(r_wls_rad, win=7, k=8.0, min_thresh_m=25.0):
    """Flagg epoker der WLS-posisjonen avviker grovt fra naboene sine.

    Ved kaldstart (eller midt i turen, ved multipath/urban canyon) kan
    satellittgeometrien vaere darlig konvergert, og enkeltepoker av WLS-losningen
    kan da vaere feil med flere HUNDRE meter (sett pa ekte turer - saerlig hoyden).
    Slikt gar rett inn i filteret som en "presis" maling (R antar bare noen fa
    meter stoy) og drar det ut av kurs - og siden Initialize() seeder starttilstanden
    direkte fra WLS-posisjonen ved startepoken, kan en enkelt slik utligger gjore
    hele kjoringen feil fra forste sekund.

    Robust median i ECEF over et lite vindu (upavirket av at bilen selv beveger seg,
    sa lenge vinduet er kort), MAD-basert terskel (med et absolutt gulv sa vi ikke
    blir for aggressive pa turer med lite/ingen stoy).
    """
    r_ecef = bk.D2E(r_wls_rad.T).T  # (N, 3)
    med = pd.DataFrame(r_ecef).rolling(win, center=True, min_periods=3).median().to_numpy()
    resid = np.linalg.norm(r_ecef - med, axis=1)
    finite = np.isfinite(resid)
    mad = np.nanmedian(np.abs(resid[finite] - np.nanmedian(resid[finite]))) if finite.any() else 0.0
    thresh = max(min_thresh_m, k * 1.4826 * mad)
    return finite & (resid <= thresh)


def _rotation_aligning(a, b):
    a_hat, b_hat = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a_hat, b_hat)
    s, c = np.linalg.norm(v), np.dot(a_hat, b_hat)
    if s < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def prepare(data_dir, verbose=False):
    """Les en tur og bygg filterets innsignaler (FRD-ramme, felles tidslinje) + fasit."""
    imu = pd.read_csv(f"{data_dir}/device_imu.csv")
    t_acc, a_raw = _imu_stream(imu, "UncalAccel")  # spesifikk kraft (med tyngdekraft) i telefonens ramme
    t_gyr, w_raw = _imu_stream(imu, "UncalGyro")   # rad/s
    del imu

    # GNSS: WLS-posisjon + Doppler-hastighet per epoke
    gnss = pd.read_csv(f"{data_dir}/device_gnss.csv", usecols=GNSS_COLS)
    t_gnss, r_wls_rad, v_dop_ned = [], [], []
    for t_ms, e in gnss.groupby("utcTimeMillis"):
        r_ecef = e[["WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]].iloc[0].to_numpy()
        lla = bk.E2D(r_ecef)
        v_ecef = _doppler_velocity_ecef(e, r_ecef)
        t_gnss.append(t_ms / 1000.0)
        r_wls_rad.append(lla)
        v_dop_ned.append(bk.TransE2L(lla) @ v_ecef if v_ecef is not None else np.full(3, np.nan))
    del gnss
    t_gnss = np.array(t_gnss)
    r_wls_rad = np.array(r_wls_rad)  # (N, 3) [rad, rad, m]
    v_dop_ned = np.array(v_dop_ned)  # (N, 3)
    pos_ok = _reject_wls_position_outliers(r_wls_rad)
    if verbose and not pos_ok.all():
        print(f"WLS-posisjon: {(~pos_ok).sum()} av {len(pos_ok)} epoker flagget som utliggere (droppes som maling inn i filteret)")

    # Fasit (finnes ikke for test-turene - da blir fasit-feltene tomme)
    gt_path = f"{data_dir}/ground_truth.csv"
    if os.path.exists(gt_path):
        gt = pd.read_csv(gt_path)
        t_gt = gt["UnixTimeMillis"].to_numpy() / 1000.0
        lla_gt_deg = gt[["LatitudeDegrees", "LongitudeDegrees", "AltitudeMeters"]].to_numpy()
        brg_gt = gt["BearingDegrees"].to_numpy() * d2r
        v_gt_ne = np.c_[gt["SpeedMps"].to_numpy() * np.cos(brg_gt), gt["SpeedMps"].to_numpy() * np.sin(brg_gt)]
    else:
        t_gt, lla_gt_deg, v_gt_ne = np.zeros(0), np.zeros((0, 3)), np.zeros((0, 2))

    # Felles tidsakse (sekunder fra forste GNSS-epoke)
    t0 = t_gnss[0]
    t_acc, t_gyr, t_gnss, t_gt = t_acc - t0, t_gyr - t0, t_gnss - t0, t_gt - t0

    # Rett opp telefonens ramme til FRD. Nivellering: gjennomsnittlig spesifikk kraft
    # over turen er ~tyngdekraften. Yaw: velg akselen der horisontal akselerasjon
    # korrelerer best med GPS-fartens tidsderivert.
    R_level = _rotation_aligning(a_raw.mean(axis=1), np.array([0.0, 0.0, -g_mps2]))
    a_lvl = R_level @ a_raw

    speed_dop = np.hypot(v_dop_ned[:, 0], v_dop_ned[:, 1])

    # Zero-velocity update (ZUPT): oppdag sammenhengende stillstand (Doppler-fart
    # naer null over flere epoker pa rad - robust mot et enkelt stoyfullt sample,
    # samme idé som robust_start under) og bruk en idealisert v=0-maling med stram
    # stoy for disse epokene istedenfor den rapporterte (stoyfulle) Doppler-farten.
    # Motivasjon: mens bilen star stille (typisk i kryss) gir ikke lenger GPS-
    # hastigheten noen kursinformasjon (retningen til en ~0-vektor er stoy), sa
    # kurs/gyrobias kan drifte fritt. Rett etter at bilen starter igjen og svinger,
    # slar denne opphopede kursfeilen fullt ut i posisjonen - sett pa ekte turer
    # (19 m avvik over noen fa sekunder rett etter en skarp sving fra stillstand).
    # En streng v=0-tvang under selve stillstanden hindrer i det minste hastighets-
    # og posisjonsfeil fra a hope seg opp i mellomtiden.
    ZUPT_SPEED_MPS = 0.3
    speed_med = pd.Series(speed_dop).rolling(3, center=True, min_periods=1).median().to_numpy()
    stationary = (speed_med < ZUPT_SPEED_MPS) & np.isfinite(speed_dop)
    v_dop_ned_zupt = v_dop_ned.copy()
    v_dop_ned_zupt[stationary] = 0.0

    dspeed = np.gradient(speed_dop, t_gnss)
    win = max(1, int(round(1.0 / np.median(np.diff(t_acc)))))
    ah_s = np.array([np.convolve(a_lvl[k], np.ones(win) / win, mode="same") for k in range(2)])
    ah_ep = np.array([np.interp(t_gnss, t_acc, ah_s[k]) for k in range(2)])
    use = np.isfinite(dspeed) & (speed_dop > 2.0)
    psi_grid = np.arange(0, 360) * d2r
    corr = np.array([np.corrcoef(np.cos(p) * ah_ep[0, use] + np.sin(p) * ah_ep[1, use], dspeed[use])[0, 1] for p in psi_grid])
    psi = psi_grid[np.nanargmax(corr)]
    if verbose:
        print(f"Yaw-justering telefon->kjoreretning: {psi * r2d:.0f} deg (korrelasjon {np.nanmax(corr):.2f})")

    c, s = np.cos(psi), np.sin(psi)
    R_frd = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ R_level
    a_frd = R_frd @ a_raw
    w_frd = R_frd @ w_raw
    w_frd_on_acc = np.array([np.interp(t_acc, t_gyr, w_frd[k]) for k in range(3)])

    # Felles tidslinje (IMU + GNSS-epoker), hold siste IMU-verdi
    t_all = np.union1d(t_acc, t_gnss)
    n = len(t_all)
    wB = np.full((3, n), np.nan)
    aB = np.full((3, n), np.nan)
    rB = np.full((3, n), np.nan)
    vB = np.full((3, n), np.nan)
    i_acc = np.searchsorted(t_all, t_acc)
    wB[:, i_acc] = w_frd_on_acc
    aB[:, i_acc] = a_frd
    i_gnss = np.searchsorted(t_all, t_gnss)
    rB[:, i_gnss[pos_ok]] = r_wls_rad[pos_ok].T  # utliggere (se pos_ok) holdes NaN -> ingen posisjonsmaling den epoken
    vB[:, i_gnss] = v_dop_ned_zupt.T  # v tvunget til 0 pa stillstand-epoker (se ZUPT ovenfor)
    zuptB = np.zeros(n, dtype=bool)
    zuptB[i_gnss[stationary]] = True
    wB = pd.DataFrame(wB.T).ffill().to_numpy().T
    aB = pd.DataFrame(aB.T).ffill().to_numpy().T

    # Krev SAMMENHENGENDE fart over terskelen (3-epoke median), ikke bare ett
    # enkelt sample. En enslig stoyete Doppler-fart (f.eks. for fa satellitter
    # rett etter kaldstart) kan ellers bli valgt som startepoke, og da seedes
    # Initialize() med en fullstendig falsk starthastighet - filteret er da
    # feil fra forste sekund og kommer seg aldri inn igjen (sett pa en reell
    # tur: farten hoppet til 4.7 m/s i ett eneste sekund, med 0.01-0.06 m/s
    # rett for og etter).
    speed_med = pd.Series(speed_dop).rolling(3, center=True, min_periods=1).median().to_numpy()
    # rolling().median() hopper stille over NaN i vinduet - kan derfor peke pa
    # en epoke der Doppler-farten SELV er NaN (Doppler-fiten feilet akkurat
    # der), mens nabopunktene glatter den over terskelen. Krev derfor at den
    # valgte epoken faktisk har en gyldig hastighet - ellers seedes
    # Initialize() med NaN og hele kjoringen blir NaN fra forste steg.
    # Krev ogsa en gyldig (ikke-utligger) WLS-posisjon ved selve startepoken, siden
    # Initialize() seeder starttilstanden direkte fra den - se _reject_wls_position_outliers().
    robust_start = np.where((speed_med >= MIN_START_SPEED_MPS) & np.isfinite(speed_dop) & pos_ok)[0]
    start_ep = int(robust_start[0]) if len(robust_start) else int(np.where((speed_dop >= MIN_START_SPEED_MPS) & pos_ok)[0][0])
    if verbose and stationary.any():
        print(f"ZUPT: {stationary.sum()} av {len(stationary)} epoker oppdaget som stillstand (v=0-maling med stram stoy)")
    P = dict(t_all=t_all, wB=wB, aB=aB, rB=rB, vB=vB, zuptB=zuptB, i_gnss=i_gnss, t_gnss=t_gnss,
             r_wls_rad=r_wls_rad, v_dop_ned=v_dop_ned, start_ep=start_ep,
             t_gt=t_gt, lla_gt_deg=lla_gt_deg, v_gt_ne=v_gt_ne,
             psi=psi, yaw_corr=np.nanmax(corr),
             t0_unix_s=t0)  # tidsaksens nullpunkt (Unix-tid), trengs for a skrive ut pa absolutte tidspunkter
    lag =DOPPLER_LAG_S.get(os.path.basename(os.path.normpath(data_dir)), 0.0)
    if verbose and lag != 0.0:
        print(f"Doppler-hastighet: korrigerer tidsforsinkelse {lag:+.2f} s for denne telefonmodellen")
    return apply_doppler_lag(P, lag)


def prepare_cached(root, trip, phone, cache_dir):
    """prepare() med disk-cache (npz), slik at gjentatte filterkjoringer slipper a lese CSV-ene."""
    path = os.path.join(cache_dir, f"{trip}__{phone}.npz")
    if not os.path.exists(path):
        P = prepare(os.path.join(root, trip, phone))
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **P)
    return load_cached(path)


def apply_doppler_lag(P, lag_s):
    """Korriger tidsforsinkelsen i doppler-hastigheten (se DOPPLER_LAG_S): malingen stemplet t
    gjelder tidspunktet t + lag_s, sa vi interpolerer tilbake til GNSS-epokene. Oppdaterer
    bade v_dop_ned og hastighetsmalingen inn i filteret (vB); ZUPT-epoker holdes pa v=0."""
    P = dict(P)
    P["dop_lag_s"] = float(lag_s)
    if lag_s == 0.0:
        return P
    t, v = P["t_gnss"], P["v_dop_ned"]
    ok = np.isfinite(v[:, 0])
    v2 = np.full_like(v, np.nan)
    for k in range(3):
        v2[ok, k] = np.interp(t[ok], t[ok] + lag_s, v[ok, k])
    i_gnss = P["i_gnss"]
    vB = P["vB"].copy()
    vB[:, i_gnss] = v2.T
    if "zuptB" in P:
        vB[:, i_gnss[P["zuptB"][i_gnss]]] = 0.0
    P["v_dop_ned"], P["vB"] = v2, vB
    return P


def load_cached(path):
    """Les en cachet tur (npz). Eldre cache-filer mangler doppler-forsinkelseskorreksjonen - den paføres da her."""
    d = np.load(path)
    P = {k: d[k] for k in d.files}
    P["start_ep"] = int(P["start_ep"])
    if "dop_lag_s" not in P:
        phone = os.path.basename(path)[:-4].split("__")[-1]
        P = apply_doppler_lag(P, DOPPLER_LAG_S.get(phone, 0.0))
    return P


def shift_imu(P, dt_s):
    """Returner en kopi av P der IMU-tidsstemplene er forskjovet med dt_s sekunder.

    Telefonens IMU er stemplet med systemklokken (utcTimeMillis), GNSS med
    GNSS-tid, og de to er ikke synkronisert - Motooka (NAVIGATION 2026, sek. 2.3)
    fant typisk +0.0..0.3 s (opptil 0.84 s) avhengig av telefonmodell.
    Konvensjon som i artikkelen: justert_IMU-tid = IMU-tid + dt_s.

    Jobber pa ferdig forbehandlet (cachet) P: IMU-samplene gjenfinnes som de
    indeksene i t_all som ikke er GNSS-epoker, pluss GNSS-epoker der aB endrer
    seg (dvs. et IMU-sample falt pa nøyaktig samme millisekund).
    """
    if dt_s == 0.0:
        return P
    t_all, aB, wB, i_gnss = P["t_all"], P["aB"], P["wB"], P["i_gnss"]
    n = len(t_all)
    is_imu = np.ones(n, dtype=bool)
    is_imu[i_gnss] = False
    same_as_prev = np.r_[False, (aB[:, 1:] == aB[:, :-1]).all(axis=0)]
    is_imu[i_gnss[~same_as_prev[i_gnss]]] = True
    t_imu = t_all[is_imu] + dt_s
    t_gnss = P["t_gnss"]

    t_new = np.union1d(t_imu, t_gnss)
    m = len(t_new)
    i_imu_new = np.searchsorted(t_new, t_imu)
    i_gnss_new = np.searchsorted(t_new, t_gnss)

    def scatter(src, idx_src, idx_dst):
        out = np.full((3, m), np.nan)
        out[:, idx_dst] = src[:, idx_src]
        return out

    wB_new = pd.DataFrame(scatter(wB, is_imu, i_imu_new).T).ffill().to_numpy().T
    aB_new = pd.DataFrame(scatter(aB, is_imu, i_imu_new).T).ffill().to_numpy().T
    rB_new = scatter(P["rB"], i_gnss, i_gnss_new)
    vB_new = scatter(P["vB"], i_gnss, i_gnss_new)
    zupt_new = np.zeros(m, dtype=bool)
    if "zuptB" in P:
        zupt_new[i_gnss_new] = P["zuptB"][i_gnss]

    Q = dict(P)
    Q.update(t_all=t_new, wB=wB_new, aB=aB_new, rB=rB_new, vB=vB_new, zuptB=zupt_new, i_gnss=i_gnss_new)
    return Q


def correction_rms(est, horizontal=True):
    """Malfunksjonen fra Motooka (lign. 38): RMS av posisjonskorreksjonene K*y over alle
    GNSS-oppdateringer. Krever ingen fasit - kan brukes pa test-turer."""
    c = est["corr"]
    c = c[:, np.isfinite(c[0])]
    if c.shape[1] == 0:
        return np.nan
    d2 = c[0] ** 2 + c[1] ** 2 + (0.0 if horizontal else c[2] ** 2)
    return float(np.sqrt(np.mean(d2)))


def prep_job(job):
    """Arbeider for parallell forbehandling: fyller cachen og returnerer bare turnavnet."""
    prepare_cached(*job)
    return job[1]


# --- Filter -------------------------------------------------------------------
def run_filter(P, params=None, t_max_s=None):
    """Kjor NavEKF15 over turen. params overstyrer NavEKF15-attributter (stoyparametre)."""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    t_all, wB, aB, rB, vB = P["t_all"], P["wB"], P["aB"], P["rB"], P["vB"]
    zuptB = P.get("zuptB")  # None for gammel cache uten ZUPT-feltet - da er ZUPT rett og slett av
    n = len(t_all)
    start_idx = P["i_gnss"][P["start_ep"]]
    t_start = P["t_gnss"][P["start_ep"]]
    end_idx = n if t_max_s is None else int(np.searchsorted(t_all, t_start + t_max_s))

    navFilt = NavEKF15()
    for k, v in p.items():
        setattr(navFilt, k, v)
    navFilt.Configure()

    near = (t_all >= t_start - 1.0) & (t_all <= t_start + 1.0)
    navFilt.Initialize(wB[:, near].mean(axis=1), aB[:, near].mean(axis=1),
                       rB[:, start_idx].copy(), vB[:, start_idx].copy())

    vEst = np.full((3, n), np.nan)
    sEst = np.full((3, n), np.nan)
    rEst = np.full((3, n), np.nan)  # [rad, rad, m]
    corr = np.full((3, n), np.nan)  # posisjonskorreksjon K*y (NED) [m] ved GNSS-oppdateringer, se correction_rms()
    for i in range(start_idx, end_idx):
        measUpdt = np.isfinite(rB[0, i]) and np.isfinite(vB[0, i])
        # ZUPT-epoke: stol mye mer pa v=0-malingen (se prepare()) enn pa normal
        # GPS-hastighetsstoy - posisjonsstoyen (rNoiseSigma_*) rores ikke.
        RMeas = None
        if measUpdt and zuptB is not None and zuptB[i]:
            RMeas = navFilt.R.copy()
            RMeas[3:6, 3:6] = ZUPT_V_NOISE_MPS**2 * np.eye(3)
        try:
            _, _, vEst[:, i], sEst[:, i], rEst[:, i] = navFilt.Update(
                measUpdt, wB[:, i], aB[:, i], rB[:, i], vB[:, i], t_all[i] - t_all[i - 1], RMeas)
        except np.linalg.LinAlgError:
            break  # filteret har divergert (singular kovarians)
        if not np.isfinite(rEst[0, i]):
            break
        if measUpdt:
            corr[:, i] = navFilt.lastCorrection[0:3]
    return dict(vEst=vEst, sEst=sEst, rEst=rEst, corr=corr, t_start=t_start, end_idx=end_idx)


# --- Evaluering mot fasit -----------------------------------------------------
def _ned_error(est_deg, ref_deg):
    out = np.full((3, len(ref_deg)), np.nan)
    for k in range(len(ref_deg)):
        ref = ref_deg[k] * np.array([d2r, d2r, 1.0])
        est = est_deg[k] * np.array([d2r, d2r, 1.0])
        out[:, k] = bk.TransE2L(ref) @ (bk.D2E(est) - bk.D2E(ref))
    return out


def gsdc_score(h):
    """Snitt av P50 og P95 av horisontal feil (samme mal som Google-konkurransen)."""
    h = h[np.isfinite(h)]
    return (np.percentile(h, 50) + np.percentile(h, 95)) / 2 if len(h) else np.nan


def evaluate(P, est, t_max_s=None, t_skip_s=T_SKIP_S):
    """Sammenlign EKF og WLS-baseline mot fasit pa fasitens tidspunkter (etter t_skip_s)."""
    t_all, t_gnss = P["t_all"], P["t_gnss"]
    t_lo = est["t_start"] + t_skip_s
    t_hi = t_all[-1] if t_max_s is None else min(t_all[-1], est["t_start"] + t_max_s)
    sel = (P["t_gt"] >= t_lo) & (P["t_gt"] <= t_hi)
    tg, ref_deg, v_ref = P["t_gt"][sel], P["lla_gt_deg"][sel], P["v_gt_ne"][sel]

    filled = np.isfinite(est["rEst"][0])
    out = dict(tg=tg, ref_deg=ref_deg, v_ref=v_ref)
    if filled.sum() < 2 or len(tg) == 0:
        out.update(score_ekf=np.nan, score_wls=np.nan)
        return out

    def at_gt(t_src, y):  # y: (3, N) -> (n_gt, 3)
        return np.array([np.interp(tg, t_src, y[k]) for k in range(3)]).T

    deg = np.array([[r2d], [r2d], [1.0]])
    ekf_deg = at_gt(t_all[filled], est["rEst"][:, filled] * deg)
    wls_deg = at_gt(t_gnss, P["r_wls_rad"].T * deg)
    err_ekf, err_wls = _ned_error(ekf_deg, ref_deg), _ned_error(wls_deg, ref_deg)
    h_ekf, h_wls = np.hypot(err_ekf[0], err_ekf[1]), np.hypot(err_wls[0], err_wls[1])

    v_ekf = at_gt(t_all[filled], est["vEst"][:, filled])
    dop_ok = np.isfinite(P["v_dop_ned"][:, 0])
    v_dop = at_gt(t_gnss[dop_ok], P["v_dop_ned"][dop_ok].T)

    out.update(ekf_deg=ekf_deg, wls_deg=wls_deg, err_ekf=err_ekf, err_wls=err_wls,
               h_ekf=h_ekf, h_wls=h_wls, v_ekf=v_ekf, v_dop=v_dop,
               vh_ekf=np.hypot(v_ekf[:, 0] - v_ref[:, 0], v_ekf[:, 1] - v_ref[:, 1]),
               vh_dop=np.hypot(v_dop[:, 0] - v_ref[:, 0], v_dop[:, 1] - v_ref[:, 1]),
               score_ekf=gsdc_score(h_ekf), score_wls=gsdc_score(h_wls))
    return out


# --- Arbeider for parallell tuning (ma ligge pa toppniva for multiprocessing) ---
def trip_score(job):
    cache_path, params, t_max_s = job
    P = load_cached(cache_path)
    E = evaluate(P, run_filter(P, params, t_max_s), t_max_s)
    return E["score_ekf"], E["score_wls"]
