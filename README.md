# Online conformal prediction for daily respiratory admissions in São Paulo

Code, data, results and an interactive panel of a study on prediction intervals for hospital demand. One-day-ahead
forecasts of respiratory admissions in São Paulo, Brazil, get intervals from eight online calibration schemes, and the
study checks whether these intervals keep their promised coverage on cold, hot and polluted days, and not only on average.

The reference of the article will be added here after publication.

## Contents

| Folder | What it holds |
|---|---|
| `data/` | daily series of admissions, air pollution and weather, 2017 to 2022 |
| `forecasts/` | one-day-ahead forecasts, 1,826 days, 2018 to 2022. `archived.csv` uses the exposures of the forecast day and `exante.csv` only those known on the eve |
| `forecaster/` | the forecasting pipeline and two scripts that rebuild and check the forecasts |
| `analysis/` | the calibration schemes, the evaluation and the figures |
| `results/`, `figures/` | every output used in the article |
| `dashboard/` | interactive panel, in English and Portuguese |

## Run

Python 3.13 was used. From the root of the repository:

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` reads the forecasts and rebuilds `results/` and `figures/` in about one minute.

To open the panel:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The panel opens at http://localhost:8501. Add `?lang=PT` to the address to open it in Portuguese.

To rebuild the forecasts themselves (optional):

```bash
python forecaster/check_linear_core.py             # refits the linear core and compares it with the archive, one minute
python forecaster/exante_walkforward.py folds 1 2  # ex-ante forecasts, about two hours with two cores
```

`forecaster/pipeline_walkforward.py` is the pipeline of the doctoral thesis, published at
https://github.com/GabrielScursone/ml-respiratory-disease-prediction-catboost-elasticnet. Only internal labels and the local path
of the data file differ from that version, and the forecasts are the same.

## Data

`data/daily_series_2017_2022.csv` has one row per day for the municipality of São Paulo, 2,191 days from 1 January 2017 to
31 December 2022, with no missing values. Exposures are single daily values for the whole municipality, and the source
database does not identify the monitoring stations.

| Column | Content | Unit | Source |
|---|---|---|---|
| `HOSPCIDX` | admissions with a principal diagnosis in ICD-10 Chapter X, J00 to J99 | admissions per day | SIH/SUS, through PCDaS/Fiocruz |
| `PM10`, `PM2_5`, `O3`, `NO2`, `SO2` | pollutants | µg/m³ | CETESB |
| `CO` | carbon monoxide | ppm | CETESB |
| `TEMPMED` | mean temperature | °C | INMET |
| `UMIDRELAT` | relative humidity | % | INMET |
| `PRECIPIT` | precipitation | mm | INMET |
| `RADIACAO` | global solar radiation | MJ/m² | INMET |
| `VELVENTO` | wind speed | m/s | INMET |
| `PRESSAOATM` | atmospheric pressure | hPa | INMET |

## Calibration schemes

`analysis/conformal.py` has the eight schemes, namely static split, rolling window, ACI, DtACI, quantile tracking, Mondrian,
ES-ACI and scaled window. The interval of each day uses only errors of earlier days. Uncertainty of the comparisons comes
from a moving-block bootstrap with 14-day blocks and 2,000 replicates.

## Where each number of the article comes from

Files of `results/archived/`, and of `results/exante/` for the ex-ante forecasts.

| File | Used in |
|---|---|
| `point_metrics.csv` | Table 1 |
| `schemes.csv`, `schemes.json` | Tables 2, A1 and A3, Figure 5 |
| `paired.json` | Table 3 |
| `maxdev_reference.json` | reference distribution of the maximum deviation |
| `cold_day_diagnostic.json`, `error_deciles.json` | Section 4.4, Figure 2 |
| `wis.json` | Table 4 |
| `alerts.json`, `reliability_corp.csv`, `roc_*.csv` | Table 5, Figure 6 |
| `sensitivity.csv` | Table A2 |
| `summary.json` | thresholds, signals, number of events, weekly profile |
| `daily_outputs.csv`, `trailing_coverage_90d.csv` | Figures 3, 4 and 7, and the panel |

## Limits

The panel is a retrospective demonstration and does not replace surveillance in real time. It assumes that the admissions of
each day are known on the next day, while SIH/SUS consolidates its records with delay.

## License

The code is under the MIT license. The data come from public sources (SIH/SUS, CETESB and INMET) and remain subject to the
terms of each source.
