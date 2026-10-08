"""
Enkel testscript for NavEKF15 (insgnss_tools) mot ekte flight-data (Proto_FLT09).

Kjøres fra rota av det klonede insgnss_tools-repoet:
    python3 test_navekf15.py

Krever: numpy, pandas, matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from insgnss_tools.NavEKF15 import NavEKF15
import insgnss_tools.BasicKinematics as bk

d2r = np.pi / 180.0
r2d = 1.0 / d2r

# --- 1. Last inn rådata -------------------------------------------------
imu = pd.read_csv("flight_data/Proto/Proto_FLT09_sensor_combined_0.csv")
gps = pd.read_csv("flight_data/Proto/Proto_FLT09_vehicle_gps_position_0.csv")

# Valgfritt: bruk kun de første N sekundene for en rask test
DURATION_S = 60.0  # sett til None for hele loggen (~530 s)

t0 = imu["timestamp"].iloc[0]
imu["t_s"] = (imu["timestamp"] - t0) / 1e6
gps["t_s"] = (gps["timestamp"] - t0) / 1e6

if DURATION_S is not None:
    imu = imu[imu["t_s"] <= DURATION_S].reset_index(drop=True)
    gps = gps[gps["t_s"] <= DURATION_S].reset_index(drop=True)

# --- 2. Konverter GPS til riktige enheter --------------------------------
gps_lat_deg = gps["lat"] * 1e-7
gps_lon_deg = gps["lon"] * 1e-7
gps_alt_m = gps["alt"] * 1e-3  # mm -> m

# --- 3. Bygg en felles, sortert tidslinje (IMU- og GPS-tidsstempler slått sammen) ---
t_all = np.union1d(imu["t_s"].to_numpy(), gps["t_s"].to_numpy())
n = len(t_all)

wB_B_rps = np.full((3, n), np.nan)   # gyro
aB_B_mps2 = np.full((3, n), np.nan)  # akselerometer
rB_D_ddm = np.full((3, n), np.nan)   # posisjon [lat_deg, lon_deg, alt_m]
vB_L_mps = np.full((3, n), np.nan)   # hastighet NED

imu_idx = np.searchsorted(t_all, imu["t_s"].to_numpy())
wB_B_rps[0, imu_idx] = imu["gyro_rad[0]"].to_numpy()
wB_B_rps[1, imu_idx] = imu["gyro_rad[1]"].to_numpy()
wB_B_rps[2, imu_idx] = imu["gyro_rad[2]"].to_numpy()
aB_B_mps2[0, imu_idx] = imu["accelerometer_m_s2[0]"].to_numpy()
aB_B_mps2[1, imu_idx] = imu["accelerometer_m_s2[1]"].to_numpy()
aB_B_mps2[2, imu_idx] = imu["accelerometer_m_s2[2]"].to_numpy()

gps_idx = np.searchsorted(t_all, gps["t_s"].to_numpy())
rB_D_ddm[0, gps_idx] = gps_lat_deg.to_numpy()
rB_D_ddm[1, gps_idx] = gps_lon_deg.to_numpy()
rB_D_ddm[2, gps_idx] = gps_alt_m.to_numpy()
vB_L_mps[0, gps_idx] = gps["vel_n_m_s"].to_numpy()
vB_L_mps[1, gps_idx] = gps["vel_e_m_s"].to_numpy()
vB_L_mps[2, gps_idx] = gps["vel_d_m_s"].to_numpy()

# --- 3b. Hold siste IMU-maling frem til neste faktiske sample (zero-order hold) ---
# t_all er en union av IMU- og GPS-tidsstemplene, og de to sensorenes tidsstempler
# treffer sa godt som aldri noyaktig samme verdi. Uten aa holde forrige IMU-verdi
# er wMeas/aMeas NaN pa alle GPS-rader, sa Update() (og dermed GPS-korreksjonen i
# MeasUpdate()) aldri kjores der -> filteret drifter rent pa dead-reckoning.
def ffill(x):
    return pd.DataFrame(x.T).ffill().to_numpy().T

wB_B_rps = ffill(wB_B_rps)
aB_B_mps2 = ffill(aB_B_mps2)

# --- 4. Kjør filteret (egen loop - fikser en svakhet i NavEKF15_All) -----
# NavEKF15_All initialiserer attityde fra IMU PÅ SAMME INDEKS som første
# gyldige GPS-punkt. Siden GPS og IMU ligger på separate tidslinjer her,
# er den indeksen som regel NaN for IMU -> hele kjøringen blir NaN.
# Løsning: initialiser fra første *faktiske* IMU-sample og første *faktiske*
# GPS-sample hver for seg (de trenger ikke være på nøyaktig samme tidssteg).
idx_imu_valid = np.where(np.isfinite(wB_B_rps[0]))[0]
idx_gps_valid = np.where(np.isfinite(rB_D_ddm[0]))[0]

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

print(f"Kjorer NavEKF15 over {n} tidssteg ({t_all[-1]:.1f} s)...")
for i in range(start_idx, n):
    wMeas = wB_B_rps[:, i]
    aMeas = aB_B_mps2[:, i]
    rMeas = rB_D_ddm[:, i] * np.array([d2r, d2r, 1.0])
    vMeas = vB_L_mps[:, i]

    dt_s = t_all[i] - t_all[i - 1]
    timeUpdt = np.isfinite(wMeas[0]) and np.isfinite(aMeas[0])
    measUpdt = np.isfinite(rMeas[0]) and np.isfinite(vMeas[0])

    if timeUpdt:
        aEst[:, i], wEst[:, i], vEst[:, i], sEst_rad[:, i], rEst_rrm = navFilt.Update(
            measUpdt, wMeas, aMeas, rMeas, vMeas, dt_s
        )
        rEst_ddm[:, i] = rEst_rrm * np.array([r2d, r2d, 1.0])
print("Ferdig.")

# --- 4b. Avviksstatistikk (EKF-estimat vs. rå GPS, på GPS-tidsstemplene) -
R_EARTH_m = 6378137.0
valid = gps_idx[(gps_idx >= start_idx) & np.isfinite(rEst_ddm[0, gps_idx])]

lat0_rad = rB_D_ddm[0, valid] * d2r
north_err_m = (rEst_ddm[0, valid] - rB_D_ddm[0, valid]) * d2r * R_EARTH_m
east_err_m = (rEst_ddm[1, valid] - rB_D_ddm[1, valid]) * d2r * R_EARTH_m * np.cos(lat0_rad)
horizErr_m = np.hypot(north_err_m, east_err_m)
altErr_m = rEst_ddm[2, valid] - rB_D_ddm[2, valid]

velErr_mps = vEst[:, valid] - vB_L_mps[:, valid]
speedErr_mps = np.linalg.norm(velErr_mps, axis=0)

def print_stats(x, label, unit):
    rmse = np.sqrt(np.mean(x**2))
    print(f"{label:20s} RMSE={rmse:7.3f} {unit}   maks={np.max(np.abs(x)):7.3f} {unit}   std={np.std(x):7.3f} {unit}")

print(f"\n--- Avvik EKF vs. GPS ({len(valid)} GPS-fix) ---")
print_stats(horizErr_m, "Horisontal posisjon", "m")
print_stats(altErr_m, "Hoyde", "m")
print_stats(velErr_mps[0], "Nord-hastighet", "m/s")
print_stats(velErr_mps[1], "Ost-hastighet", "m/s")
print_stats(velErr_mps[2], "Ned-hastighet", "m/s")
print_stats(speedErr_mps, "Total hastighet", "m/s")

# --- 5. Plot resultat -------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

axes[0, 0].plot(rEst_ddm[1], rEst_ddm[0], "b-", label="EKF-estimat")
axes[0, 0].plot(gps_lon_deg, gps_lat_deg, "r.", markersize=2, label="Ra GPS")
axes[0, 0].set_xlabel("Lengdegrad")
axes[0, 0].set_ylabel("Breddegrad")
axes[0, 0].set_title("Bane: EKF vs. ra GPS")
axes[0, 0].legend()
axes[0, 0].ticklabel_format(useOffset=False)

axes[0, 1].plot(t_all, rEst_ddm[2], "b-", label="EKF hoyde")
axes[0, 1].plot(gps["t_s"], gps_alt_m, "r.", markersize=2, label="Ra GPS hoyde")
axes[0, 1].set_xlabel("Tid [s]")
axes[0, 1].set_ylabel("Hoyde [m]")
axes[0, 1].set_title("Hoyde over tid")
axes[0, 1].legend()

axes[1, 0].plot(t_all, sEst_rad[0] * r2d, label="roll")
axes[1, 0].plot(t_all, sEst_rad[1] * r2d, label="pitch")
axes[1, 0].plot(t_all, sEst_rad[2] * r2d, label="yaw")
axes[1, 0].set_xlabel("Tid [s]")
axes[1, 0].set_ylabel("Grader")
axes[1, 0].set_title("Estimert attityde")
axes[1, 0].legend()

axes[1, 1].plot(t_all, vEst[0], label="vN")
axes[1, 1].plot(t_all, vEst[1], label="vE")
axes[1, 1].plot(t_all, vEst[2], label="vD")
axes[1, 1].set_xlabel("Tid [s]")
axes[1, 1].set_ylabel("Hastighet [m/s]")
axes[1, 1].set_title("Estimert hastighet (NED)")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("navekf15_test_result.png", dpi=130)
print("Plott lagret som navekf15_test_result.png")