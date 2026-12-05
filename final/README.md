# Final solution

This folder contains only what is needed to reproduce the final result:
the base code the filter builds on, and the code that produces the submission to Kaggle
([Google Smartphone Decimeter Challenge 2023](https://www.kaggle.com/competitions/smartphone-decimeter-2023)).
Experiments, sweeps and earlier versions sit in the rest of the repository.

| Solution | Kaggle private | Kaggle public |
|---|---|---|
| Phone's WLS (baseline) | 4.862 | 4.013 |
| Tightly coupled, base station, two passes, forward only (`submission_base3.csv`) | 1.797 | 1.748 |
| Final solution: as above, but smoothed forward and backward (`submission_smoother.csv`) | **1.474** | **1.462** |

## Contents

| Folder / file | Contents |
|---|---|
| `grunnkode/` | The base code unchanged: `NavEKF15.py` and `BasicKinematics.py` from [NorthStarUAS/insgnss_tools](https://github.com/NorthStarUAS/insgnss_tools) (Curtis L. Olson, MIT license, see `LICENSE-insgnss_tools`). Kept here for reference and not used by the code below |
| `insgnss_tools/NavEKF15.py` | The filter as it is used: the base code with a corrected H matrix, a soft innovation gate and `ApplyCorrection` |
| `insgnss_tools/BasicKinematics.py` | Coordinate transformations and quaternions (same as the base code) |
| `sdc2023_ekf/sdc2023.py` | Preprocessing of a trip, loosely coupled filter, evaluation against ground truth |
| `sdc2023_ekf/sdc2023_tc.py` | Tightly coupled filter: one measurement per satellite, robust measurement update, carrier phase, clock states, two-pass screening, and the smoother (`run_smoother_tc`): the filter is run forward and backward in time and the two are merged, weighted by their covariances |
| `sdc2023_ekf/dgnss.py` | Base-station corrections (NOAA CORS) |
| `sdc2023_ekf/make_submission.py` | Builds the submission file for Kaggle |
| `sdc2023_ekf/test_navekf15_tc.py` | One training trip against ground truth, with a map |
| `sdc2023_ekf/kaggle/submission_smoother.csv` | The submission that gave 1.474 m (the previous one, `submission_base3.csv` with 1.797 m, sits in `sdc2023_ekf/kaggle/` in the repository) |

Compare `grunnkode/NavEKF15.py` with `insgnss_tools/NavEKF15.py` to see what was changed in the filter itself.

## Running

Requires Python 3.12 with `numpy`, `pandas` and `scipy`.

The code needs these folders, either in this folder or in the one above (as they sit in the repository):

| Folder | What | Where from |
|---|---|---|
| `smartphone-decimeter-2023/` | The dataset (16 GB) | Kaggle |
| `sdc2023_cache*/` | Cache | Created automatically on first run |
| `basestasjon/` | Base-station data | Downloaded from NOAA automatically |
| `verktoy/crx2rnx.exe` | Unpacking of base-station data | [RTKLIB_EX 2.5.1](https://github.com/rtklibexplorer/RTKLIB) |

```
python final/sdc2023_ekf/test_navekf15_tc.py                             # one training trip against ground truth, with a map
python final/sdc2023_ekf/make_submission.py --base --smoother --name submission_x   # Kaggle file in final/sdc2023_ekf/kaggle/
python final/sdc2023_ekf/make_submission.py --base --name submission_x              # without the smoother (gives 1.797)
```

The only difference from `sdc2023_ekf/` in the repository is the path to the dataset at the top of `sdc2023.py`.

Code comments are in Norwegian.
