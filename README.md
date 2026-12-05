# ProsjektOppgaveEKF

Kalman filter (NavEKF15, 15 error states) for smartphone GNSS/INS positioning, tested on the
[Google Smartphone Decimeter Challenge 2023](https://www.kaggle.com/competitions/smartphone-decimeter-2023).

The filter was built up step by step from loosely coupled (the phone's WLS position + Doppler) to tightly
coupled with one measurement per satellite, carrier phase with float ambiguities, clock states, base-station
corrections, two-pass screening and forward–backward smoothing in time.

| Solution | Kaggle private | Kaggle public |
|---|---|---|
| Phone's WLS (baseline) | 4.862 | 4.013 |
| Tightly coupled filter with phase | 3.600 | 2.889 |
| + clock states | 3.132 | 2.605 |
| + base station | 2.406 | 1.841 |
| + corrected phase sign (Samsung A) | 2.372 | 1.841 |
| + two-pass screening | 1.797 | 1.748 |
| + forward–backward smoothing | **1.474** | **1.462** |

The final solution is collected in [`final/`](final/): only the code needed to reproduce
1.474 m, with its own README.

Full description of the filter, all parameters and results:
[sdc2023_ekf/dokumentasjon/NavEKF15_SDC2023_dokumentasjon_v2.docx](sdc2023_ekf/dokumentasjon/NavEKF15_SDC2023_dokumentasjon_v2.docx).

Code comments and the documentation file are in Norwegian.

## Contents

| Folder / file | Contents |
|---|---|
| `insgnss_tools/NavEKF15.py` | The Kalman filter itself (time update, measurement update, `ApplyCorrection`) |
| `insgnss_tools/BasicKinematics.py` | Coordinate transformations and quaternions |
| `sdc2023_ekf/sdc2023.py` | Preprocessing of a trip, loosely coupled filter, evaluation against ground truth |
| `sdc2023_ekf/sdc2023_tc.py` | Tightly coupled filter: robust measurement update, phase, clock states, two passes and forward–backward smoothing |
| `sdc2023_ekf/dgnss.py` | Base-station corrections (NOAA CORS) |
| `sdc2023_ekf/make_submission.py` | Builds the submission file for Kaggle |
| `sdc2023_ekf/score_*.py`, `pooled_score.py` | Evaluation on all training trips |
| `sdc2023_ekf/test_navekf15_tc.py` | A single trip, with a map |
| `sdc2023_ekf/dokumentasjon/` | The documentation (Word) and the script that generates it |
| `final/` | The final solution on its own: base code, filter and the submission that gave 1.474 m |

## Running

Requires Python 3.12 with `numpy`, `pandas`, `scipy` (and `python-docx` for the documentation).

These folders must sit in the root of the repository, and are not included in git:

| Folder | What | Where from |
|---|---|---|
| `smartphone-decimeter-2023/` | The dataset (16 GB) | Kaggle |
| `sdc2023_cache*/` | Cache | Created automatically on first run |
| `basestasjon/` | Base-station data | Downloaded from NOAA automatically |
| `verktoy/crx2rnx.exe` | Unpacking of base-station data | [RTKLIB_EX 2.5.1](https://github.com/rtklibexplorer/RTKLIB) |

```
python sdc2023_ekf/score_base.py                                   # all training trips, with and without base station
python sdc2023_ekf/make_submission.py --base --name submission_x   # Kaggle file in sdc2023_ekf/kaggle/
```

## Earlier work

The scripts from before the tightly coupled filter sit in the root and are run from there (they use relative paths).

| File | Contents |
|---|---|
| `sdc2023.py`, `test_navekf15_sdc2023.py` | First version of the preprocessing and loosely coupled filter on GSDC (one trip, with plots) |
| `run_sdc2023_batch.py` | Loosely coupled filter on all trips → `sdc2023_batch_results.csv` |
| `tune_sdc2023.py` | Coordinate search for filter parameters (led to overfitting, not adopted) → `sdc2023_tuned_params.json` |
| `tune_time_offset.py` | Search for the time offset between IMU and GNSS → `sdc2023_time_offset.csv` |
| `sweep_doplag.py` | Measurement of Doppler lag per phone (found 0.25 s on the Mi 8) |
| `sweep_ekf_params.py` | Sweep of measurement noise in the loosely coupled filter |
| `rtklib_eval.py`, `test_ekf_rtklib.py` | RTKLIB solution on its own and as a measurement into the filter |
| `test_navekf15_phone.py` | The filter on my own iPhone recordings (Sensor Logger), data in `Rustbyggdata/`, `phone_data/`, `phone_data2/` |
| `insgnss_tools/test_NavEKF15.py` | The filter on flight data from the original repository (`flight_data/`, not included in git) |
| `rtklib/*.py`, `rtklib/sweep_py.sh`, `*.conf` | Running and sweeping RTKLIB, residuals per signal (`pr_resid.py`), Doppler model (`test_dop.py`) |
| `rtklib/rtklib-py/src/` | Everett's rtklib-py (MIT) with my own additions in `rtkpos.py`: `use_doppler`, `inno_gate`, `accel_always`, `dop_raim` |
| `rtklib/android_rinex/src/` | Rokubun's android_rinex (BSD 2) with `MAX_ADRU` as an environment variable in `gnsslogger.py` |

## Origin and license

`insgnss_tools/NavEKF15.py` and `BasicKinematics.py` come from
[NorthStarUAS/insgnss_tools](https://github.com/NorthStarUAS/insgnss_tools) (Curtis L. Olson, MIT license,
see `LICENSE-insgnss_tools`). The first commit in this repository is the original files unchanged; the changes
to the filter are in the commit after it.

Ideas for the clock states, base-station corrections, phase sign and screening are taken from Taro Suzuki's
open code for GSDC 2023 ([taroz/gsdc2023](https://github.com/taroz/gsdc2023)) and Motooka (NAVIGATION, 2026).
