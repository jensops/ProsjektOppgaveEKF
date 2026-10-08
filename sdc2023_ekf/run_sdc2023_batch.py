"""
Kjorer test_navekf15_sdc2023.py (uten plott) pa mange SDC2023-turer og
samler feilstatistikk mot fasit i sdc2023_batch_results.csv.

Kan kjores fra hvor som helst:
    python sdc2023_ekf/run_sdc2023_batch.py [--n 20] [--workers 6]   # tilfeldig utvalg
    python sdc2023_ekf/run_sdc2023_batch.py --all
Resultatet lagres i denne mappen.
"""
import argparse
import glob
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_CSV = os.path.join(HERE, "sdc2023_batch_results.csv")

sys.stdout.reconfigure(encoding="utf-8")  # feilmeldinger kan inneholde ikke-cp1252-tegn

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join(REPO, "smartphone-decimeter-2023", "sdc2023", "train"))
ap.add_argument("--all", action="store_true")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

runs = sorted(tuple(p.split(os.sep)[-3:-1]) for p in glob.glob(os.path.join(args.root, "*", "*", "device_imu.csv")))
if not args.all:
    random.Random(args.seed).shuffle(runs)
    runs = sorted(runs[: args.n])

NUM = r"([\d.]+)"
PATTERNS = {
    "yaw_deg": r"Yaw-justering .*?: (\d+) deg",
    "yaw_corr": r"korrelasjon ([-\d.]+)\)",
    "n_pts": r"Feil mot fasit \((\d+) punkter",
    "h_wls_rmse": rf"Horisontal posisjon, WLS \(baseline\)\s+RMSE=\s*{NUM}",
    "h_ekf_rmse": rf"Horisontal posisjon, EKF\s+RMSE=\s*{NUM}",
    "alt_wls_rmse": rf"Hoyde, WLS \(baseline\)\s+RMSE=\s*{NUM}",
    "alt_ekf_rmse": rf"Hoyde, EKF\s+RMSE=\s*{NUM}",
    "v_dop_rmse": rf"Horisontal hastighet, Doppler\s+RMSE=\s*{NUM}",
    "v_ekf_rmse": rf"Horisontal hastighet, EKF\s+RMSE=\s*{NUM}",
    "score_wls": rf"GSDC-score.*WLS={NUM} m",
    "score_ekf": rf"GSDC-score.*EKF={NUM} m",
}

def run(trip_phone):
    trip, phone = trip_phone
    r = subprocess.run([sys.executable, os.path.join(HERE, "test_navekf15_sdc2023.py"), trip, phone, "--root", args.root, "--no-plot"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    row = {"trip": trip, "phone": phone}
    for k, pat in PATTERNS.items():
        m = re.search(pat, r.stdout)
        row[k] = float(m.group(1)) if m else None
    if r.returncode != 0:
        row["error"] = (r.stderr.strip().splitlines() or ["?"])[-1][:120]
    print(f"[{'ok ' if r.returncode == 0 else 'FEIL'}] {trip}/{phone}", flush=True)
    return row

with ThreadPoolExecutor(args.workers) as ex:
    rows = list(ex.map(run, runs))

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
ok = df[df["score_ekf"].notna()].copy()
print(f"\n{len(ok)} av {len(df)} kjoringer fullfort. Resultater i {OUT_CSV}")
if len(ok):
    ok["diff"] = ok["score_ekf"] - ok["score_wls"]
    pd.set_option("display.width", 200)
    print(f"\nGSDC-score, median: WLS={ok.score_wls.median():.2f} m, EKF={ok.score_ekf.median():.2f} m")
    print(f"EKF bedre enn WLS pa {(ok['diff'] < 0).sum()} av {len(ok)} turer")
    print("\nVerste 8 (EKF minst bedre / verre enn WLS):")
    print(ok.sort_values("diff", ascending=False).head(8)[["trip", "phone", "score_wls", "score_ekf", "yaw_corr"]].to_string(index=False))
    print("\nHoyde-RMSE, median: WLS=%.2f m, EKF=%.2f m" % (ok.alt_wls_rmse.median(), ok.alt_ekf_rmse.median()))
if "error" in df:
    print("\nFeil:")
    print(df[df["error"].notna()][["trip", "phone", "error"]].to_string(index=False))
