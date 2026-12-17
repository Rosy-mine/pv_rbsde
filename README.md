# pv_rbsde

Data, code and calibrated parameters for the manuscript

> **Assessment of Photovoltaic System Output Variability Induced by Meteorological
> Uncertainty Using a Reflected Backward Stochastic Differential Equation Approach**
> (submitted to *Energy*, 2026)

The repository contains the four hourly meteorological datasets used in the paper,
the full simulation and least-squares Monte Carlo (LSMC) pipeline, the calibrated
stochastic-differential-equation parameters, and the tidy data behind every figure
and table. A single command regenerates all of it from the raw CSV files.

---

## 1. Repository layout

```
pv_rbsde/
├── code/                        # companion Python package
│   ├── config.py                # all model, system and simulation parameters
│   ├── fetch_data.py            # NASA POWER API download (or local CSV / demo)
│   ├── download_all.py          # download and cache the four sites
│   ├── preprocess.py            # cleaning, clear-sky index, SDE calibration
│   ├── forward_sde.py           # forward simulation of (k, T, v)
│   ├── rbsde_lsmc.py            # PV physics + reflected BSDE / LSMC solver
│   ├── analysis.py              # Figures 1-6 and Tables 5-6
│   ├── run_pipeline.py          # end-to-end run
│   ├── export_figure_data.py    # tidy tables + SQLite export used below
│   └── requirements.txt
├── data/
│   ├── Tibet_Lhasa.csv          # hourly GHI, T2M, WS2M (UTC+8)
│   ├── Jiangsu_Nantong.csv
│   ├── Sichuan_Chengdu.csv
│   ├── Gansu_Dunhuang.csv
│   ├── nasa_power_queries.json  # exact API URLs used for the four files
│   └── README.md                # data dictionary
├── results/
│   ├── params_<site>.json       # calibrated SDE parameters (Table 3)
│   ├── summary.json             # every number quoted in the text
│   ├── rbsde.sqlite             # all tables below, queryable
│   ├── tables/                  # tidy CSV/npz data behind Figures 1-6
│   │   ├── fig1_daily_energy.csv
│   │   ├── fig2_clipping_daily.csv
│   │   ├── fig3_shares.csv
│   │   ├── fig4_benchmark_daily.csv
│   │   ├── fig5_isr_sweep.csv
│   │   ├── fig6_multisite.csv
│   │   ├── simulation_samples.npz
│   │   └── verification.json
│   └── figures/                 # Figures 1-6 (PNG)
│       └── figures_new/         # manuscript variants (line / pie layouts)
├── docs/
│   └── FIGURE_DATA.md           # figure/table -> file mapping
├── LICENSE                      # MIT (code)
└── LICENSE-data                 # CC BY 4.0 (data, tables, figures)
```

---

## 2. Data sources and provenance

### 2.1 Hourly meteorology

All meteorological series are **real observations/reanalysis**, not synthetic data.
They were retrieved from the NASA **POWER** project (Prediction Of Worldwide Energy
Resources, https://power.larc.nasa.gov), hourly endpoint, community `RE`
(renewable energy), parameters:

| Column | NASA POWER parameter | Unit | Role |
|---|---|---|---|
| `GHI`  | `ALLSKY_SFC_SW_DWN` | W m-2 | irradiance / clear-sky index |
| `T2M`  | `T2M`               | degC  | ambient temperature |
| `WS2M` | `WS2M`              | m s-1 | wind speed |

* Period: **1 January 2014 – 31 December 2023** (10 full years, 87,648 hourly rows
  per site, no missing values).
* Timestamps: NASA POWER returns UTC; the files store **UTC+8** local time. The
  first record is 2014-01-01 08:00 and the last is 2024-01-01 07:00, so the first
  and last calendar days are partial and are excluded from daily aggregation.
* The exact request URL for each site is in `data/nasa_power_queries.json` and is
  also constructed by `code/fetch_data.py`. Retrieval date: October 2026.

| Site | Latitude | Longitude | Elevation | Climate |
|---|---|---|---|---|
| Tibet (Lhasa)     | 29.65 N | 91.10 E  | 3650 m | high-altitude, strong irradiance |
| Jiangsu (Nantong) | 31.98 N | 120.89 E | 6 m    | coastal, humid, high cloudiness |
| Sichuan (Chengdu) | 30.66 N | 104.06 E | 500 m  | basin, cloudy/rainy |
| Gansu (Dunhuang)  | 40.14 N | 94.66 E  | 1139 m | arid desert, clear skies |

NASA POWER data are produced by NASA and are free of restrictions; please
acknowledge NASA POWER and cite the dataset when reusing the CSV files.

### 2.2 Simulation settings

Everything is in `code/config.py`: PV array 20 x 235 Wp, 4.45 kW AC inverter,
ISR = 1.0, NOCT = 46 degC, M = 3000 paths, dt = 0.25 h, simulation year 2019,
seed = 42, LSMC basis degree 2, risk-neutral generator (gamma = 0). The LCOE
inputs follow the Paiva et al. (2017) system. Calibrated SDE parameters for each
site are in `results/params_<site>.json`.

---

## 3. Reproducing the results

```bash
python -m pip install -r code/requirements.txt

# full pipeline (figures + summary.json), offline from the bundled CSVs
python code/run_pipeline.py --source csv

# tidy data behind every figure + SQLite database
python code/export_figure_data.py
```

`export_figure_data.py` re-solves the 365 daily RBSDEs with the archived settings
(about 45 s on a laptop) and writes `results/tables/` and `results/rbsde.sqlite`.
`results/tables/verification.json` compares the rerun with `results/summary.json`:
the mean daily energy agrees to **4e-15 kWh**, i.e. the pipeline is bit-for-bit
reproducible up to floating-point summation order.

Key reference values (Lhasa, 2019, M = 3000):

| Quantity | Value |
|---|---|
| Mean daily expected energy | 0.8354 kWh |
| Median / 95 % band | 0.8700 / [0.5123, 1.0915] kWh |
| Mean clipping loss K_T | 0.003278 kWh/day |
| VaR(95 %) / CVaR(95 %) of K_T | 0.01971 / 0.02957 kWh/day |
| Uncertainty shares (G / T / v / jump) | 98.96 % / 0.89 % / 0.15 % / 0 % |
| RMSE / CRPS / coverage vs deterministic | 0.3734 / 0.2453 / 72.05 % |
| Multi-site mean energy (Nantong / Chengdu / Dunhuang) | 0.3278 / 0.4166 / 0.7017 kWh/day |

---

## 4. Figure and table mapping

See `docs/FIGURE_DATA.md` for the complete list. In short:

| Paper element | File |
|---|---|
| Figure 1 (daily energy) | `results/tables/fig1_daily_energy.csv`, `results/figures/fig1_daily_energy_line.png` |
| Figure 2 (clipping loss) | `results/tables/fig2_clipping_daily.csv`, `simulation_samples.npz` |
| Figure 3 (decomposition) | `results/tables/fig3_shares.csv` |
| Figure 4 (benchmark) | `results/tables/fig4_benchmark_daily.csv` |
| Figure 5 (ISR / LCOE) | `results/tables/fig5_isr_sweep.csv` |
| Figure 6 (multi-site) | `results/tables/fig6_multisite.csv` |
| Table 3 (calibrated parameters) | `results/params_<site>.json` |
| Table 5 (clipping statistics) | `results/figures/table_clipping.csv` |
| Table 6 (benchmark) | `results/figures/table_benchmark.csv` |
| All numbers in the text | `results/summary.json` |

---

## 5. Data dictionary

`data/<site>.csv` — 87,648 rows, header `datetime,GHI,T2M,WS2M`.

`results/tables/fig1_daily_energy.csv` — `date, Y0_kWh` (365 rows; expected
deliverable energy of each simulated day).

`results/tables/fig2_clipping_daily.csv` — `date, mean_kWh, p95_kWh, cvar95_kWh`
(per-day statistics of the reflected term K_T).

`results/tables/simulation_samples.npz` — `K_paths` and `E_paths`, float32 arrays
of shape (365, 3000): pathwise clipped energy and delivered energy for every
simulated day and Monte-Carlo path.

`results/tables/fig3_shares.csv` — `component, share` (irradiance, temperature,
wind, cloud jump).

`results/tables/fig4_benchmark_daily.csv` — `date, deterministic_kWh, rbsde_kWh,
lo95_kWh, hi95_kWh` (deterministic benchmark, RBSDE mean, 95 % predictive band).

`results/tables/fig5_isr_sweep.csv` — `isr, energy_kWh, clipping_kWh,
lcoe_usd_per_kWh`.

`results/tables/fig6_multisite.csv` — `site, e_mean_kWh, share_G, share_T,
share_v, share_jump`.

`results/rbsde.sqlite` — the same content as relational tables: `sites`,
`params`, `daily_energy`, `clipping_daily`, `benchmark_daily`, `shares`,
`isr_sweep`, `multisite`, `model_config`.

---

## 6. Licence

* Code (`code/`): MIT, see `LICENSE`.
* CSV/npz tables, SQLite database, figures and calibrated parameters: CC BY 4.0,
  see `LICENSE-data`.
* NASA POWER source data: public domain, courtesy of NASA POWER
  (https://power.larc.nasa.gov).

## 7. Citation

If you use these data or code, please cite the article above (authors, *Energy*,
2026; DOI to be added) and this repository. A `CITATION.cff` will be added once
the article DOI is assigned.
