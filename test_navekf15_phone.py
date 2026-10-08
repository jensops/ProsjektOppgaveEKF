"""
NavEKF15 (insgnss_tools) mot iPhone-data logget med Sensor Logger-appen.

Forventer CSV-filene fra Sensor Logger (Accelerometer, Gravity, Gyroscope,
Location, Barometer) i mappen DATA_DIR under repo-roten.

Kjores fra rota av repoet:
    python3 test_navekf15_phone.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PostGIS setter en systembred PROJ_LIB med for gammel proj.db, som gjor at
# pyproj/contextily feiler. Bruk rasterio sin proj-database i stedet.
import sys
_rasterio_proj_dir = os.path.join(sys.prefix, "Lib", "site-packages", "rasterio", "proj_data")
if os.path.isdir(_rasterio_proj_dir):
    os.environ["PROJ_LIB"] = _rasterio_proj_dir
import contextily as ctx

from insgnss_tools.NavEKF15 import NavEKF15
import insgnss_tools.BasicKinematics as bk

d2r = np.pi / 180.0
r2d = 1.0 / d2r
DATA_DIR = "Rustbyggdata"

# Under denne farten er GPS-kursen for stoyete til a brukes som heading-maling.
GPS_HEADING_MIN_SPEED_MPS = 0.5
# Vekt pa GPS-kurs mot gyro-integrasjon (0 = av, 1 = hopp rett til GPS-kursen).
# Av som standard: pseudo-headingen ga litt darligere resultat (5.06 m RMSE mot
# 4.04 m uten) og forstyrrer Kalman-kovariansen.
GPS_HEADING_GAIN = 0.0

# Sekunder i starten som droppes fra plott og statistikk (GPS-losningen er
# upalitelig for den har konvergert).
T_SKIP_S = 5.0

# --- 1. Last inn rådata ---------------------------------------------------
accel = pd.read_csv(f"{DATA_DIR}/Accelerometer.csv")       # "user acceleration", tyngdekraft fjernet
gravity = pd.read_csv(f"{DATA_DIR}/Gravity.csv")            # tyngdekraftvektor i body-ramme
gyro = pd.read_csv(f"{DATA_DIR}/Gyroscope.csv")              # rad/s
loc = pd.read_csv(f"{DATA_DIR}/Location.csv")                 # GPS
try:
    baro = pd.read_csv(f"{DATA_DIR}/Barometer.csv")           # kun til visualisering, IKKE brukt i filteret enna
except pd.errors.EmptyDataError:
    print("Advarsel: Barometer.csv er tom - hopper over barometerplott")
    baro = pd.DataFrame()

# NavEKF15 forventer rå spesifikk kraft (med tyngdekraft), mens Sensor Loggers
# Accelerometer.csv er tyngdekraft-kompensert. Legg tyngdekraften tilbake.
assert len(accel) == len(gravity) == len(gyro), "Forventet samme antall rader/samplingstidspunkt"
t_imu = accel["seconds_elapsed"].to_numpy()

aB_B_mps2_apple = np.vstack([
    (accel["x"] + gravity["x"]).to_numpy(),
    (accel["y"] + gravity["y"]).to_numpy(),
    (accel["z"] + gravity["z"]).to_numpy(),
])
wB_B_rps_apple = np.vstack([
    gyro["x"].to_numpy(),
    gyro["y"].to_numpy(),
    gyro["z"].to_numpy(),
])

# --- 1b. Apples device-ramme -> FRD-ramme ---------------------------------
# Apples akser (X=hoyre, Y=mot toppen, Z=ut av skjermen) er ikke FRD-rammen
# NavEKF15 forventer. Rotasjonen bygges fra den malte tyngdekraften: i ro skal
# spesifikk kraft peke [0, 0, -g] i FRD. Samme rotasjon brukes pa gyro og
# akselerometer. Dette retter opp roll/pitch, men ikke yaw-avvik mellom
# telefonen og gangretningen.

def rotation_aligning(a, b):
    """Roter vektor a til å peke samme vei som b (Rodrigues' formel)."""
    a_hat = a / np.linalg.norm(a)
    b_hat = b / np.linalg.norm(b)
    v = np.cross(a_hat, b_hat)
    s = np.linalg.norm(v)
    c = np.dot(a_hat, b_hat)
    if s < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)

calib_mask = t_imu <= (t_imu[0] + 2.0)  # antar telefonen holdes noenlunde i ro de forste ~2s
rest_vector = aB_B_mps2_apple[:, calib_mask].mean(axis=1)
g_mps2 = 9.80665
R_apple2frd = rotation_aligning(rest_vector, np.array([0.0, 0.0, -g_mps2]))
print(f"Malt 'ro-vektor' (Apple-akser): {rest_vector} (|.|={np.linalg.norm(rest_vector):.3f})")
print(f"Rotasjonsmatrise Apple->FRD:\n{R_apple2frd}")

aB_B_mps2_raw = R_apple2frd @ aB_B_mps2_apple
wB_B_rps_raw = R_apple2frd @ wB_B_rps_apple

# --- 2. GPS: posisjon + hastighet (fra speed/bearing) ---------------------
t_gps = loc["seconds_elapsed"].to_numpy()
valid_gps = (loc["speed"].to_numpy() >= 0) & (loc["bearing"].to_numpy() >= 0)

lat_deg = loc["latitude"].to_numpy()
lon_deg = loc["longitude"].to_numpy()
alt_m = loc["altitude"].to_numpy()
hacc_m = loc["horizontalAccuracy"].to_numpy()  # telefonens egen anslåtte GPS-nøyaktighet [m]
vacc_m = loc["verticalAccuracy"].to_numpy()
sacc_mps = loc["speedAccuracy"].to_numpy()
# speedAccuracy er -1 nar speed/bearing er ugyldig - bruk konservativ fallback.
sacc_mps = np.where(sacc_mps > 0, sacc_mps, 5.0)

bearing_rad = loc["bearing"].to_numpy() * d2r
speed_mps = loc["speed"].to_numpy()
vN = np.where(valid_gps, speed_mps * np.cos(bearing_rad), np.nan)
vE = np.where(valid_gps, speed_mps * np.sin(bearing_rad), np.nan)
vD = np.where(valid_gps, 0.0, np.nan)  # ingen vertikal hastighet fra telefon-GPS -> antar 0

# --- 3. Bygg en felles, sortert tidslinje ----------------------------------
t_all = np.union1d(t_imu, t_gps)
n = len(t_all)

wB_B_rps = np.full((3, n), np.nan)
aB_B_mps2 = np.full((3, n), np.nan)
rB_D_ddm = np.full((3, n), np.nan)
vB_L_mps = np.full((3, n), np.nan)

imu_idx = np.searchsorted(t_all, t_imu)
wB_B_rps[:, imu_idx] = wB_B_rps_raw
aB_B_mps2[:, imu_idx] = aB_B_mps2_raw

gps_idx = np.searchsorted(t_all, t_gps)
rB_D_ddm[0, gps_idx] = lat_deg
rB_D_ddm[1, gps_idx] = lon_deg
rB_D_ddm[2, gps_idx] = alt_m
vB_L_mps[0, gps_idx] = vN
vB_L_mps[1, gps_idx] = vE
vB_L_mps[2, gps_idx] = vD

# Telefonens rapporterte nøyaktighet per fix, brukt til å vekte hver
# måleoppdatering (R) i stedet for filterets faste standardstøy.
rAcc_m = np.full((3, n), np.nan)
vAcc_mps = np.full((3, n), np.nan)
rAcc_m[0, gps_idx] = hacc_m
rAcc_m[1, gps_idx] = hacc_m
rAcc_m[2, gps_idx] = vacc_m
vAcc_mps[0, gps_idx] = sacc_mps
vAcc_mps[1, gps_idx] = sacc_mps
vAcc_mps[2, gps_idx] = 1.0  # ingen vertikal-hastighet-noyaktighet fra telefonen -> filterets default

# --- 3b. Hold siste IMU-verdi mellom samples -------------------------------
# IMU- og GPS-tidsstemplene treffer aldri samme indeks pa den sammenslatte
# tidslinjen. Uten hold er gyro/aksel NaN pa GPS-radene, sa Update() (og dermed
# MeasUpdate()) kjores aldri der. GPS-data fylles ikke fremover, sa
# MeasUpdate() trigges fortsatt bare pa ekte GPS-fix.
wB_B_rps = pd.DataFrame(wB_B_rps.T).ffill().to_numpy().T
aB_B_mps2 = pd.DataFrame(aB_B_mps2.T).ffill().to_numpy().T

# --- 4. Kjør filteret ------------------------------------------------------
idx_imu_valid = np.where(np.isfinite(wB_B_rps[0]))[0]
idx_gps_valid = np.where(np.isfinite(rB_D_ddm[0]) & np.isfinite(vB_L_mps[0]))[0]

navFilt = NavEKF15()
navFilt.Configure()

w0 = wB_B_rps[:, idx_imu_valid[0]].copy()
a0 = aB_B_mps2[:, idx_imu_valid[0]].copy()
p0 = rB_D_ddm[:, idx_gps_valid[0]].copy() * np.array([d2r, d2r, 1.0])
v0 = vB_L_mps[:, idx_gps_valid[0]].copy()
navFilt.Initialize(w0, a0, p0, v0)

start_idx = max(idx_imu_valid[0], idx_gps_valid[0])

aEst = np.full((3, n), np.nan)
wEst = np.full((3, n), np.nan)
vEst = np.full((3, n), np.nan)
sEst_rad = np.full((3, n), np.nan)
rEst_ddm = np.full((3, n), np.nan)

print(f"Kjorer NavEKF15 over {n} tidssteg ({t_all[-1]:.1f} s) med iPhone-data...")
for i in range(start_idx, n):
    wMeas = wB_B_rps[:, i]
    aMeas = aB_B_mps2[:, i]
    rMeas = rB_D_ddm[:, i] * np.array([d2r, d2r, 1.0])
    vMeas = vB_L_mps[:, i]

    dt_s = t_all[i] - t_all[i - 1]
    timeUpdt = np.isfinite(wMeas[0]) and np.isfinite(aMeas[0])
    measUpdt = np.isfinite(rMeas[0]) and np.isfinite(vMeas[0])

    # Per-fix målestøy (R) fra telefonens rapporterte nøyaktighet
    RMeas = None
    if measUpdt:
        RMeas = np.diag([
            rAcc_m[0, i]**2, rAcc_m[1, i]**2, rAcc_m[2, i]**2,
            vAcc_mps[0, i]**2, vAcc_mps[1, i]**2, vAcc_mps[2, i]**2,
        ])

    if timeUpdt:
        aEst[:, i], wEst[:, i], vEst[:, i], sEst_rad[:, i], rEst_rrm = navFilt.Update(
            measUpdt, wMeas, aMeas, rMeas, vMeas, dt_s, RMeas
        )
        rEst_ddm[:, i] = rEst_rrm * np.array([r2d, r2d, 1.0])

        # Pseudo-heading fra GPS-kurs (komplementærblanding, ikke en ekte
        # Kalman-oppdatering). Av når GPS_HEADING_GAIN = 0.
        speed_here = np.hypot(vMeas[0], vMeas[1])
        if measUpdt and speed_here >= GPS_HEADING_MIN_SPEED_MPS:
            hdgMeas_rad = np.mod(np.arctan2(vMeas[1], vMeas[0]), 2 * np.pi)
            rpy_rad = bk.Quat2Euler(navFilt.qEst_BL)
            hdgErr_rad = np.mod(hdgMeas_rad - rpy_rad[2] + np.pi, 2 * np.pi) - np.pi
            newYaw_rad = rpy_rad[2] + GPS_HEADING_GAIN * hdgErr_rad
            navFilt.qEst_BL = bk.Euler2Quat(np.array([rpy_rad[0], rpy_rad[1], newYaw_rad]))
            navFilt.P[8, 8] *= (1.0 - GPS_HEADING_GAIN)  # vi er nå litt sikrere på heading
            sEst_rad[2, i] = newYaw_rad  # oppdater ogsa det lagrede plottepunktet
print("Ferdig.")

# --- 4b. Masker bort de forste T_SKIP_S sekundene --------------------------
# Filteret kjorer over alt, men oppstarten teller ikke i plott/statistikk.
t_eval_start_s = t_all[start_idx] + T_SKIP_S
mask_all = t_all >= t_eval_start_s
mask_gps = t_gps >= t_eval_start_s

# --- 5. Plot ----------------------------------------------------------------
# Kartfliser ligger i Web Mercator (EPSG:3857). Vi projiserer punktene vare dit
# i stedet for a la contextily reprojisere kartet, sa banen ikke far avvik mot
# bakgrunnen.
from pyproj import Transformer
_to_webmerc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_to_lonlat = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
# EUREF89 / UTM32N, brukt i CSV-eksportene (matcher ArcGIS/QGIS i EPSG:25832).
_to_utm32 = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)

xEst_m, yEst_m = _to_webmerc.transform(rEst_ddm[1, mask_all], rEst_ddm[0, mask_all])
xGps_m, yGps_m = _to_webmerc.transform(lon_deg[mask_gps], lat_deg[mask_gps])

# Kartutsnitt: banens bounding box med litt luft, og en figur med samme
# aspektforhold slik at det ikke blir tomme felt rundt kartet.
BANE_ZOOM_OUT_FACTOR = 1.5
xc = (np.nanmin([xEst_m.min(), xGps_m.min()]) + np.nanmax([xEst_m.max(), xGps_m.max()])) / 2
yc = (np.nanmin([yEst_m.min(), yGps_m.min()]) + np.nanmax([yEst_m.max(), yGps_m.max()])) / 2
xhalf = (np.nanmax([xEst_m.max(), xGps_m.max()]) - np.nanmin([xEst_m.min(), xGps_m.min()])) / 2 * BANE_ZOOM_OUT_FACTOR
yhalf = (np.nanmax([yEst_m.max(), yGps_m.max()]) - np.nanmin([yEst_m.min(), yGps_m.min()])) / 2 * BANE_ZOOM_OUT_FACTOR

# Begrens hvor avlangt utsnittet blir (nesten rett gatur gir ellers en smal boks).
BANE_MAX_ASPECT = 2.2
if xhalf > yhalf * BANE_MAX_ASPECT:
    yhalf = xhalf / BANE_MAX_ASPECT
elif yhalf > xhalf * BANE_MAX_ASPECT:
    xhalf = yhalf / BANE_MAX_ASPECT

FIG_AREA_IN2 = 160.0
fig_w = np.sqrt(FIG_AREA_IN2 * xhalf / yhalf)
fig_h = FIG_AREA_IN2 / fig_w

fig_bane, ax_bane = plt.subplots(figsize=(fig_w, fig_h))

# Telefonens anslatte GPS-nøyaktighet som gjennomsiktig felt rundt hvert punkt.
from matplotlib.patches import Circle
hacc_m_eval = hacc_m[mask_gps]
for x, y, r in zip(xGps_m, yGps_m, hacc_m_eval):
    if np.isfinite(r):
        ax_bane.add_patch(Circle((x, y), r, color="red", alpha=0.06, lw=0, zorder=1))
print(f"GPS horisontal-nøyaktighet (rapportert av telefonen) etter oppvarming: "
      f"median={np.nanmedian(hacc_m_eval):.1f} m, maks={np.nanmax(hacc_m_eval):.1f} m")

ax_bane.plot(xEst_m, yEst_m, "b-", label="EKF-estimat", zorder=3)
ax_bane.plot(xGps_m, yGps_m, "r.-", markersize=4, label="Ra GPS", zorder=3)
ax_bane.set_xlabel("Lengdegrad")
ax_bane.set_ylabel("Breddegrad")
ax_bane.set_title("Bane: EKF vs. ra GPS (NTNU Glosshaugen)")
ax_bane.legend()
ax_bane.set_aspect("equal")
ax_bane.set_xlim(xc - xhalf, xc + xhalf)
ax_bane.set_ylim(yc - yhalf, yc + yhalf)

# Vis aksene i lengde-/breddegrad selv om dataene plottes i Web Mercator-meter.
def _fmt_lon(x, pos):
    lon, _ = _to_lonlat.transform(x, yc)
    return f"{lon:.4f}"

def _fmt_lat(y, pos):
    _, lat = _to_lonlat.transform(xc, y)
    return f"{lat:.4f}"

ax_bane.xaxis.set_major_formatter(plt.FuncFormatter(_fmt_lon))
ax_bane.yaxis.set_major_formatter(plt.FuncFormatter(_fmt_lat))

import xyzservices
kartverket_topo = xyzservices.TileProvider(
    name="Kartverket topografisk norgeskart",
    url="https://cache.kartverket.no/v1/wmts/1.0.0/topo/default/webmercator/{z}/{y}/{x}.png",
    attribution="© Kartverket",
)

try:
    # Fast hoyt zoom-niva: "auto" gir for lav opplosning nar viewporten er zoomet ut.
    ctx.add_basemap(ax_bane, source=kartverket_topo, zoom=18)
except Exception as e:
    print(f"Advarsel: kunne ikke hente bakgrunnskart ({e})")
fig_bane.tight_layout()
fig_bane.savefig("navekf15_phone_bane.png", dpi=200)
print("Bane-plott lagret som navekf15_phone_bane.png")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

axes[0, 0].plot(xEst_m, yEst_m, "b-", label="EKF-estimat")
axes[0, 0].plot(xGps_m, yGps_m, "r.-", markersize=4, label="Ra GPS")
axes[0, 0].set_xlabel("Lengdegrad")
axes[0, 0].set_ylabel("Breddegrad")
axes[0, 0].set_title("Bane: EKF vs. ra GPS (NTNU Glosshaugen)")
axes[0, 0].legend()
axes[0, 0].set_aspect("equal")
axes[0, 0].set_xlim(xc - xhalf, xc + xhalf)
axes[0, 0].set_ylim(yc - yhalf, yc + yhalf)
axes[0, 0].xaxis.set_major_formatter(plt.FuncFormatter(_fmt_lon))
axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(_fmt_lat))
try:
    ctx.add_basemap(axes[0, 0], source=kartverket_topo, zoom=18)
except Exception as e:
    print(f"Advarsel: kunne ikke hente bakgrunnskart ({e})")

axes[0, 1].plot(t_all[mask_all], rEst_ddm[2, mask_all], "b-", label="EKF hoyde")
axes[0, 1].plot(t_gps[mask_gps], alt_m[mask_gps], "r.-", markersize=4, label="Ra GPS hoyde")
if len(baro) > 0:
    baro_mask = baro["seconds_elapsed"].to_numpy() >= t_eval_start_s
    baro_rel_alt = alt_m[np.isfinite(alt_m)][0] + baro["relativeAltitude"].to_numpy()
    axes[0, 1].plot(baro["seconds_elapsed"][baro_mask], baro_rel_alt[baro_mask], "g--", label="Barometer (relativ, ikke i filteret)")
axes[0, 1].set_xlabel("Tid [s]")
axes[0, 1].set_ylabel("Hoyde [m]")
axes[0, 1].set_title("Hoyde over tid")
axes[0, 1].legend()

axes[1, 0].plot(t_all[mask_all], sEst_rad[0, mask_all] * r2d, label="roll")
axes[1, 0].plot(t_all[mask_all], sEst_rad[1, mask_all] * r2d, label="pitch")
axes[1, 0].plot(t_all[mask_all], sEst_rad[2, mask_all] * r2d, label="yaw")
axes[1, 0].set_xlabel("Tid [s]")
axes[1, 0].set_ylabel("Grader")
axes[1, 0].set_title("Estimert attityde")
axes[1, 0].legend()

axes[1, 1].plot(t_all[mask_all], vEst[0, mask_all], label="vN")
axes[1, 1].plot(t_all[mask_all], vEst[1, mask_all], label="vE")
axes[1, 1].plot(t_all[mask_all], vEst[2, mask_all], label="vD")
axes[1, 1].set_xlabel("Tid [s]")
axes[1, 1].set_ylabel("Hastighet [m/s]")
axes[1, 1].set_title("Estimert hastighet (NED)")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("navekf15_phone_test_result.png", dpi=130)
print("Plott lagret som navekf15_phone_test_result.png")

# --- 6. Avviksstatistikk mot ra GPS (ikke uavhengig fasit) -----------------
# EKF-estimatet finnes bare pa IMU-tidssteg, sa bruk naermeste fylte
# EKF-indeks for hvert GPS-punkt (etter T_SKIP_S).
gps_idx_eval = gps_idx[mask_gps]
lat_deg_eval = lat_deg[mask_gps]
lon_deg_eval = lon_deg[mask_gps]

filled = np.where(np.isfinite(rEst_ddm[0]))[0]
if len(filled) > 1 and len(gps_idx_eval) > 0:
    nearest = filled[np.searchsorted(filled, gps_idx_eval).clip(0, len(filled) - 1)]
    lat_est = rEst_ddm[0, nearest]
    lon_est = rEst_ddm[1, nearest]
    lat_err = (lat_est - lat_deg_eval) * 111320
    lon_err = (lon_est - lon_deg_eval) * 111320 * np.cos(np.mean(lat_deg_eval) * d2r)
    horiz_err = np.sqrt(lat_err**2 + lon_err**2)
    print(f"Horisontalt avvik EKF vs. ra GPS (etter {T_SKIP_S:.0f}s oppvarming): RMSE={np.sqrt(np.mean(horiz_err**2)):.2f} m, maks={horiz_err.max():.2f} m")

    # --- 7. Eksporter til CSV for ArcGIS Online ---------------------------
    # (A) ra GPS-punkter med avviks-kolonne, (B) EKF-bane nedsamplet til ~1 Hz.
    utm32_e_gps, utm32_n_gps = _to_utm32.transform(lon_deg_eval, lat_deg_eval)
    export_gps = pd.DataFrame({
        "tid_s": t_gps[mask_gps],
        "lat": lat_deg_eval,
        "lon": lon_deg_eval,
        "utm32_e": utm32_e_gps,  # EUREF89 / UTM32N (EPSG:25832)
        "utm32_n": utm32_n_gps,
        "hoyde_m": alt_m[mask_gps],
        "fart_mps": np.where(valid_gps[mask_gps], speed_mps[mask_gps], np.nan),
        "avvik_m": horiz_err,
    })
    export_gps.to_csv("gps_bane.csv", index=False)
    print(f"Eksportert {len(export_gps)} GPS-punkter til gps_bane.csv")

    t_ekf = t_all[filled]
    lat_ekf = rEst_ddm[0, filled]
    lon_ekf = rEst_ddm[1, filled]
    alt_ekf = rEst_ddm[2, filled]
    ekf_eval_mask = t_ekf >= t_eval_start_s
    t_ekf = t_ekf[ekf_eval_mask]
    lat_ekf = lat_ekf[ekf_eval_mask]
    lon_ekf = lon_ekf[ekf_eval_mask]
    alt_ekf = alt_ekf[ekf_eval_mask]
    keep = [0]
    for i in range(1, len(t_ekf)):
        if t_ekf[i] - t_ekf[keep[-1]] >= 1.0:
            keep.append(i)
    keep = np.array(keep)
    utm32_e_ekf, utm32_n_ekf = _to_utm32.transform(lon_ekf[keep], lat_ekf[keep])
    export_ekf = pd.DataFrame({
        "tid_s": t_ekf[keep],
        "lat": lat_ekf[keep],
        "lon": lon_ekf[keep],
        "utm32_e": utm32_e_ekf,  # EUREF89 / UTM32N (EPSG:25832)
        "utm32_n": utm32_n_ekf,
        "hoyde_m": alt_ekf[keep],
    })
    export_ekf.to_csv("ekf_bane.csv", index=False)
    print(f"Eksportert {len(export_ekf)} EKF-punkter (nedsamplet, ~1/sek) til ekf_bane.csv")
