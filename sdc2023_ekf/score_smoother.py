"""
Sammenlign tett koblet filter kjort forover, bakover og slatt sammen (glatting begge veier)
pa alle forbehandlede treningsturer, delt pa tuning- og kontrollturer.

    python sdc2023_ekf/score_smoother.py [--workers 11]
"""
import argparse
import glob
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")
METHODS = ["forover", "bakover", "sammen"]


def job(a):
    trip, phone = a
    try:
        P, S = tc.load_trip(ROOT, trip, phone)
        sm = tc.run_smoother_tc(P, S)
        hs = [sdc.evaluate(P, e)["h_ekf"] for e in (sm["fwd"], sm["bwd"], sm)]
        return trip, phone, hs, ""
    except Exception as e:
        return trip, phone, [np.array([np.nan])] * 3, f"{type(e).__name__}: {e}"[:100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))]
    tuned = set(open(os.path.join(HERE, "turer_brukt_til_tuning.txt")).read().split())
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(job, runs))
    rows = [dict(trip=t, phone=p, gruppe="tuning" if f"{t}__{p}" in tuned else "kontroll", feil=err,
                 **{m: sdc.gsdc_score(h) for m, h in zip(METHODS, hs)}) for t, p, hs, err in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "score_smoother.csv"), index=False)
    print(f"{len(df)} turer, {int((df.feil != '').sum())} feilet\n")
    print(f"{'utvalg':16s} {'metode':8s} {'median/tur':>10s} {'snitt/tur':>10s} {'samlet':>7s} {'P50':>6s} {'P95':>6s}")
    for label, mask in [("tuning", df.gruppe == "tuning"), ("kontroll", df.gruppe == "kontroll"), ("alle", df.gruppe != "")]:
        for i, m in enumerate(METHODS):
            h = np.concatenate([res[j][2][i] for j in np.where(mask)[0]])
            h = h[np.isfinite(h)]
            p50, p95 = np.percentile(h, 50), np.percentile(h, 95)
            print(f"{label + ' (' + str(int(mask.sum())) + ')':16s} {m:8s} {df[mask][m].median():10.2f} {df[mask][m].mean():10.2f} {(p50 + p95) / 2:7.2f} {p50:6.2f} {p95:6.2f}")
    d = df["sammen"] - df["forover"]
    print(f"\nSlatt sammen mot forover: bedre pa {(d < -0.01).sum()} turer, darligere pa {(d > 0.01).sum()}, median endring {d.median():+.2f} m")
    print(f"Bakover mot forover: bedre pa {(df.bakover < df.forover - 0.01).sum()} turer, darligere pa {(df.bakover > df.forover + 0.01).sum()}")
    print("\nPer telefon (median score per tur):")
    print(df.groupby("phone")[METHODS].median().round(2).assign(n=df.groupby("phone").size()).sort_values("n", ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
