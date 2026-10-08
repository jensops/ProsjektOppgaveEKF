"""Eksperiment: korriger tidsforsinkelsen i doppler-hastigheten per telefonmodell (pa cachede turer)."""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import sdc2023 as sdc

LAG = {"mi8": -0.25, "sm-s908b": -0.15, "samsungs22ultra": -0.14, "sm-a217m": -0.11}
DEFAULT_LAG = 0.05

def shift_doppler(P, lag):
    """Doppler-malingen stemplet t gjelder egentlig tidspunkt t+lag -> interpoler tilbake til epokene."""
    t = P["t_gnss"]; v = P["v_dop_ned"]; ok = np.isfinite(v[:, 0])
    v2 = np.full_like(v, np.nan)
    for k in range(3):
        v2[:, k] = np.interp(t, t[ok] + lag, v[ok, k])
    v2[~ok] = np.nan
    Q = dict(P); vB = P["vB"].copy(); ig = P["i_gnss"]
    z = P["zuptB"][ig] if "zuptB" in P else np.zeros(len(ig), bool)
    vB[:, ig] = v2.T
    vB[:, ig[z]] = 0.0
    Q["vB"] = vB; Q["v_dop_ned"] = v2
    return Q

def job(a):
    path, params, tmax, mode = a
    d = np.load(path); P = {k: d[k] for k in d.files}; P["start_ep"] = int(P["start_ep"])
    phone = os.path.basename(path)[:-4].split("__")[1]
    if mode == "lag":
        P = shift_doppler(P, LAG.get(phone, DEFAULT_LAG))
    elif mode == "lag_big":   # bare de store, kjente forsinkelsene
        if phone in LAG: P = shift_doppler(P, LAG[phone])
    E = sdc.evaluate(P, sdc.run_filter(P, params, tmax), tmax)
    return E["score_ekf"], E["score_wls"]

V = lambda s: dict(vNoiseSigma_NE_mps=s, vNoiseSigma_D_mps=2 * s)
VARIANTS = [("standard", {}, "none"), ("lag", {}, "lag"), ("lag_big", {}, "lag_big"),
            ("lag v0.15", V(0.15), "lag"), ("lag v0.10", V(0.10), "lag"), ("lag v0.07", V(0.07), "lag"),
            ("v0.15", V(0.15), "none")]

if __name__ == "__main__":
    tmax = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    tmax = tmax if tmax > 0 else None
    paths = sorted(glob.glob("sdc2023_cache/*.npz")); phones = [os.path.basename(p)[:-4].split("__")[1] for p in paths]
    res = {}
    with ProcessPoolExecutor(11) as ex:
        for name, params, mode in VARIANTS:
            r = list(ex.map(job, [(p, params, tmax, mode) for p in paths]))
            res[name] = np.array([x[0] for x in r])
            print(f"{name:12s} median {np.nanmedian(res[name]):.2f}  snitt {np.nanmean(np.minimum(res[name], 15)):.2f}  "
                  f"bedre enn standard pa {(res[name] < res['standard'] - 1e-9).sum():2d}/{len(paths)}  verste {np.nanmax(res[name]):.1f}", flush=True)
    df = pd.DataFrame(res); df["phone"] = phones
    pd.set_option("display.width", 250)
    print(df.groupby("phone").median().round(2).assign(n=df.groupby("phone").size()).to_string())
    df.insert(0, "trip", [os.path.basename(p)[:-4] for p in paths]); df.to_csv("sweep_doplag.csv", index=False)
