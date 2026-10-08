# ProsjektOppgaveEKF

Kalman-filter (NavEKF15, 15 feiltilstander) for GNSS/INS-posisjonering med smarttelefon, testet på
[Google Smartphone Decimeter Challenge 2023](https://www.kaggle.com/competitions/smartphone-decimeter-2023).

Filteret er bygget ut steg for steg fra løst koblet (telefonens WLS-posisjon + Doppler) til tett koblet
med én måling per satellitt, bærebølgefase med flyttallsambiguiteter, klokketilstander, basestasjonskorreksjon
og to runder med siling.

| Løsning | Kaggle privat | Kaggle offentlig |
|---|---|---|
| Telefonens WLS (baseline) | 4,862 | 4,013 |
| Tett koblet filter med fase | 3,600 | 2,889 |
| + klokketilstander | 3,132 | 2,605 |
| + basestasjon | 2,406 | 1,841 |
| + rettet fortegn på fasen (Samsung A) | 2,372 | 1,841 |
| + to runder med siling | **1,797** | **1,748** |

Full beskrivelse av filteret, alle parametre og resultater:
[sdc2023_ekf/dokumentasjon/NavEKF15_SDC2023_dokumentasjon_v2.docx](sdc2023_ekf/dokumentasjon/NavEKF15_SDC2023_dokumentasjon_v2.docx).

## Innhold

| Mappe / fil | Innhold |
|---|---|
| `insgnss_tools/NavEKF15.py` | Selve Kalman-filteret (tidsoppdatering, måleoppdatering, `ApplyCorrection`) |
| `insgnss_tools/BasicKinematics.py` | Koordinattransformasjoner og kvaternioner |
| `sdc2023_ekf/sdc2023.py` | Forbehandling av en tur, løst koblet filter, evaluering mot fasit |
| `sdc2023_ekf/sdc2023_tc.py` | Tett koblet filter: robust måleoppdatering, fase, klokketilstander, to runder |
| `sdc2023_ekf/dgnss.py` | Basestasjonskorreksjon (NOAA CORS) |
| `sdc2023_ekf/make_submission.py` | Lager innsendingsfil til Kaggle |
| `sdc2023_ekf/score_*.py`, `pooled_score.py` | Evaluering på alle treningsturene |
| `sdc2023_ekf/test_navekf15_tc.py` | Én tur, med kart |
| `sdc2023_ekf/dokumentasjon/` | Dokumentasjonen (Word) og skriptet som lager den |

## Kjøre

Krever Python 3.12 med `numpy`, `pandas`, `scipy` (og `python-docx` for dokumentasjonen).

Disse mappene må ligge i rota av repoet, og er ikke med i git:

| Mappe | Hva | Hvor fra |
|---|---|---|
| `smartphone-decimeter-2023/` | Datasettet (16 GB) | Kaggle |
| `sdc2023_cache*/` | Mellomlagring | Lages automatisk første gang |
| `basestasjon/` | Basedata | Lastes ned fra NOAA automatisk |
| `verktoy/crx2rnx.exe` | Utpakking av basedata | [RTKLIB_EX 2.5.1](https://github.com/rtklibexplorer/RTKLIB) |

```
python sdc2023_ekf/score_base.py                                   # alle treningsturer, med og uten basestasjon
python sdc2023_ekf/make_submission.py --base --name submission_x   # Kaggle-fil i sdc2023_ekf/kaggle/
```

## Opphav og lisens

`insgnss_tools/NavEKF15.py` og `BasicKinematics.py` kommer fra
[NorthStarUAS/insgnss_tools](https://github.com/NorthStarUAS/insgnss_tools) (Curtis L. Olson, MIT-lisens,
se `LICENSE-insgnss_tools`). Den første commiten i dette repoet er originalfilene uendret; endringene i
filteret ligger i commiten etter.

Ideer til klokketilstander, basestasjonskorreksjon, fortegn på fasen og siling er hentet fra Taro Suzukis
åpne kode for GSDC 2023 ([taroz/gsdc2023](https://github.com/taroz/gsdc2023)) og Motooka (NAVIGATION, 2026).
