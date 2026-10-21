# Endelig løsning

Denne mappen inneholder bare det som trengs for å gjenskape det endelige resultatet:
grunnkoden filteret bygger på, og koden som gir innsendingen til Kaggle
([Google Smartphone Decimeter Challenge 2023](https://www.kaggle.com/competitions/smartphone-decimeter-2023)).
Forsøk, sveip og tidligere utgaver ligger i resten av repoet.

| Løsning | Kaggle privat | Kaggle offentlig |
|---|---|---|
| Telefonens WLS (baseline) | 4,862 | 4,013 |
| Tett koblet, base, to runder, bare forover (`submission_base3.csv`) | 1,797 | 1,748 |
| Endelig løsning: som over, men glattet forover og bakover (`submission_smoother.csv`) | **1,474** | **1,462** |

## Innhold

| Mappe / fil | Innhold |
|---|---|
| `grunnkode/` | Grunnkoden uendret: `NavEKF15.py` og `BasicKinematics.py` fra [NorthStarUAS/insgnss_tools](https://github.com/NorthStarUAS/insgnss_tools) (Curtis L. Olson, MIT-lisens, se `LICENSE-insgnss_tools`). Ligger her som referanse og brukes ikke av koden under |
| `insgnss_tools/NavEKF15.py` | Filteret slik det brukes: grunnkoden med rettet H-matrise, myk innovasjonsport og `ApplyCorrection` |
| `insgnss_tools/BasicKinematics.py` | Koordinattransformasjoner og kvaternioner (lik grunnkoden) |
| `sdc2023_ekf/sdc2023.py` | Forbehandling av en tur, løst koblet filter, evaluering mot fasit |
| `sdc2023_ekf/sdc2023_tc.py` | Tett koblet filter: én måling per satellitt, robust måleoppdatering, bærebølgefase, klokketilstander, to runder med siling, og glatter (`run_smoother_tc`): filteret kjøres forover og bakover i tid og slås sammen vektet med kovariansene |
| `sdc2023_ekf/dgnss.py` | Basestasjonskorreksjon (NOAA CORS) |
| `sdc2023_ekf/make_submission.py` | Lager innsendingsfilen til Kaggle |
| `sdc2023_ekf/test_navekf15_tc.py` | Én treningstur mot fasit, med kart |
| `sdc2023_ekf/kaggle/submission_smoother.csv` | Innsendingen som ga 1,474 m (den forrige, `submission_base3.csv` med 1,797 m, ligger i `sdc2023_ekf/kaggle/` i repoet) |

Sammenlign `grunnkode/NavEKF15.py` med `insgnss_tools/NavEKF15.py` for å se hva som er endret i selve filteret.

## Kjøre

Krever Python 3.12 med `numpy`, `pandas` og `scipy`.

Koden trenger disse mappene, enten i denne mappen eller i mappen over (slik de ligger i repoet):

| Mappe | Hva | Hvor fra |
|---|---|---|
| `smartphone-decimeter-2023/` | Datasettet (16 GB) | Kaggle |
| `sdc2023_cache*/` | Mellomlagring | Lages automatisk første gang |
| `basestasjon/` | Basedata | Lastes ned fra NOAA automatisk |
| `verktoy/crx2rnx.exe` | Utpakking av basedata | [RTKLIB_EX 2.5.1](https://github.com/rtklibexplorer/RTKLIB) |

```
python final/sdc2023_ekf/test_navekf15_tc.py                             # én treningstur mot fasit, med kart
python final/sdc2023_ekf/make_submission.py --base --smoother --name submission_x   # Kaggle-fil i final/sdc2023_ekf/kaggle/
python final/sdc2023_ekf/make_submission.py --base --name submission_x              # uten glatter (gir 1,797)
```

Eneste forskjell fra `sdc2023_ekf/` i repoet er stien til datasettet øverst i `sdc2023.py`.
