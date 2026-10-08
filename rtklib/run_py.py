"""
Kjor rtklib-py (Everetts Python-port av RTKLIB demo5) pa en telefon-tur.

    python rtklib/run_py.py NAVN [--phone pixel5] [--set "accelh=0.2" "use_doppler=True" ...]

Hver kjoring far sin egen mappe rtklib/pyruns/NAVN/PHONE/ med egen kopi av
konfigurasjonen (rtklib-py importerer den som modulen __ppk_config), slik at
flere varianter kan kjores parallelt. Resultatet skrives til
rtklib/pyruns/NAVN/PHONE.pos i samme format som rnx2rtkp (leses av rtklib_eval.read_pos).
"""
import argparse
import datetime
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "rtklib-py", "src")

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--trip", default="2020-12-10-22-52-us-ca-sjc-c")
ap.add_argument("--phone", default="pixel5")
ap.add_argument("--rover", default="rover_adru03.obs")
ap.add_argument("--base", default=os.path.join(HERE, "base", "2020345", "slac_l1l5.obs"))
ap.add_argument("--nav", default=os.path.join(HERE, "base", "2020345", "brdc.rnx"))
# SLAC ITRF2020 (epoke 2020.95) - IKKE posisjonen i RINEX-hodet (den er NAD83, ~2 m feil)
ap.add_argument("--rb", type=float, nargs=3, default=[-2703116.306, -4291766.774, 3854248.069])
ap.add_argument("--set", nargs="*", default=[], help='overstyr konfig, f.eks. "accelh=0.2"')
ap.add_argument("--maxepoch", type=int, default=None)
ap.add_argument("--trace", type=int, default=0)
args = ap.parse_args()

out_dir = os.path.join(HERE, "pyruns", args.name)
run_dir = os.path.join(out_dir, args.phone)  # egen mappe per telefon: kjoringene skriver forward.pos/backward.pos hit
sys.dont_write_bytecode = True  # ellers kan en gammel __ppk_config.pyc bli gjenbrukt
os.makedirs(run_dir, exist_ok=True)
cfg_txt = open(os.path.join(HERE, "config_phone_base.py"), encoding="utf-8").read()
cfg_txt += "\n# --- overstyringer fra kommandolinjen ---\n" + "\n".join(args.set) + "\n"
with open(os.path.join(run_dir, "__ppk_config.py"), "w", encoding="utf-8") as f:
    f.write(cfg_txt)

sys.path.insert(0, SRC)
sys.path.insert(0, run_dir)
os.chdir(run_dir)

import __ppk_config as cfg  # noqa: E402
import rinex as rn  # noqa: E402
import rtkcmn as gn  # noqa: E402
from rtkpos import rtkinit  # noqa: E402
from postpos import procpos  # noqa: E402
import numpy as np  # noqa: E402

if args.trace > 0:
    sys.stderr = open(os.path.join(run_dir, f"{args.phone}.trace"), "w")
gn.tracelevel(args.trace)
nav = rtkinit(cfg)
nav.maxepoch = args.maxepoch

t0 = time.time()
rov = rn.rnx_decode(cfg)
rov.decode_obsfile(nav, os.path.join(HERE, "work", f"{args.trip}__{args.phone}", args.rover), args.maxepoch)
base = rn.rnx_decode(cfg)
base.decode_obsfile(nav, args.base, None)
nav.rb = np.array(args.rb)
rov.decode_nav(args.nav, nav)

fp_stat = open(os.path.join(run_dir, f"{args.phone}.stat"), "w")
sol = procpos(nav, rov, base, fp_stat)
fp_stat.close()

D2R = gn.rCST.D2R
GPS0 = datetime.datetime(1980, 1, 6)
with open(os.path.join(out_dir, f"{args.phone}.pos"), "w") as f:
    f.write("%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns\n")
    for s in sol:
        if s.stat == gn.SOLQ_NONE:
            continue
        wk, sec = gn.time2gpst(s.t)
        t = GPS0 + datetime.timedelta(weeks=int(wk), seconds=float(sec))
        llh = gn.ecef2pos(s.rr[0:3])
        f.write("%s %14.9f %14.9f %10.4f %3d %3d\n" % (t.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3],
                                                    llh[0] / D2R, llh[1] / D2R, llh[2], s.stat, s.ns))
print(f"\n{args.name}/{args.phone}: {len(sol)} epoker, {time.time() - t0:.0f} s", file=sys.__stdout__)
