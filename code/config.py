# -*- coding: utf-8 -*-
"""
pv_rbsde -- configuration.

All parameters used across the pipeline live here. Edit this file
before running `python run_pipeline.py`.

Units:
  - irradiance G : W/m^2
  - temperature  : degC
  - wind speed   : m/s
  - power        : kW (DC: P_PV; AC: P_AC, P_out)
  - energy       : kWh
"""

# ----------------------------------------------------------------------
# 1. Study sites. Site 0 is the main site; sites 1..n are the
#    multi-province comparison sites (Result 6).
# ----------------------------------------------------------------------
SITES = [
    dict(name="Tibet_Lhasa",      label="Tibet (Lhasa)",      lat=29.65,  lon=91.10,  elev=3650.0, tz="Asia/Shanghai"),
    dict(name="Jiangsu_Nantong",  label="Jiangsu (Nantong)",  lat=31.98,  lon=120.89, elev=6.0,    tz="Asia/Shanghai"),
    dict(name="Sichuan_Chengdu",  label="Sichuan (Chengdu)",  lat=30.66,  lon=104.06, elev=500.0,  tz="Asia/Shanghai"),
    dict(name="Gansu_Dunhuang",   label="Gansu (Dunhuang)",   lat=40.14,  lon=94.66,  elev=1139.0, tz="Asia/Shanghai"),
]

MAIN_SITE_INDEX = 0            # which SITES entry is the main site

# ----------------------------------------------------------------------
# 2. Data source
#    source = "nasa_power" : automatic download from NASA POWER API
#             "csv"        : local CSV files, one per site, in data/,
#                            file name: <site name>.csv
#                            columns: datetime(GMT+8), GHI(W/m2),
#                                     T2M(degC), WS2M(m/s)
#             "demo"       : built-in synthetic data (no network needed)
# ----------------------------------------------------------------------
DATA = dict(
    source="nasa_power",        # nasa_power | csv | demo
    start_year=2014,
    end_year=2023,              # recommend >= 5 years (Paiva used 12)
    resolution_h=1.0,           # hourly data
    csv_dir="data",             # used when source = "csv"
)

# ----------------------------------------------------------------------
# 3. PV system parameters (adjust to the module/inverter datasheets)
#    Defaults follow the Paiva et al. (2017) system: Sun Earth 235 Wp
#    module + Eltek THEIA 4.4 kW inverter (IET Renew. Power Gener.).
# ----------------------------------------------------------------------
SYSTEM = dict(
    P_STC=0.235,                 # kW, module rated DC power at STC
    n_modules=20,                # modules per string x strings -> array size
    G_STC=1000.0,                # W/m2, STC reference irradiance
    NOCT=46.0,                   # degC, nominal operating cell temperature
    beta_wind=0.0,               # wind-cooling coefficient in NOCT formula
                                 #  (0.0 = ignore wind cooling; set ~0.05 if data available)
    gamma_temp=0.0042,           # /degC, module temperature coefficient (positive)
    inverter_eta=dict(
        model="schmidt",         # "schmidt" | "piecewise"
        eta_10=0.95,             # efficiency at 10% load
        eta_50=0.97,             # efficiency at 50% load
        eta_100=0.962,           # efficiency at 100% load
        eta_const=0.96,          # used when model="piecewise"
    ),
    P_inv_nom=4.45,              # kW, inverter nominal AC power (Eltek THEIA 4.4)
    ISR=1.0,                     # inverter sizing ratio R_S = P_PVnom / P_invAC
                                 # P_inv,max = (P_STC*n_modules) / ISR
)

# ----------------------------------------------------------------------
# 4. Economics for LCOE (Result 5), Paiva-style
# ----------------------------------------------------------------------
ECON = dict(
    module_cost_usd_per_kWp=864.81,     # 2015 Brazil market (Paiva Table 3)
    bos_cost_usd_per_kWp=194.68,
    inverter_cost_usd_per_kW=397.89,    # for a 4.5 kWp class system
    implementation_pct=0.15,            # +15% of system cost
    om_pct=0.02,                        # O&M = 2% of initial investment / year
    discount_rate=0.12,
    lifetime_years=25,
    degradation_per_year=0.008,
    inverter_exchange_year=10,          # one inverter replacement at year 10
)

# ----------------------------------------------------------------------
# 5. Simulation settings
# ----------------------------------------------------------------------
SIM = dict(
    dt_h=0.25,                 # forward-Euler time step in hours
    M_paths=3000,              # Monte-Carlo paths per day
    seed=42,
    sim_years=[2019],          # which year(s) of the dataset to run the
                               # daily RBSDE on (Result 1-4); use a full
                               # year for annual statistics
)

# ----------------------------------------------------------------------
# 6. RBSDE / LSMC solver settings
# ----------------------------------------------------------------------
LSMC = dict(
    basis_degree=2,            # polynomial degree of regression basis
    gamma=0.0,                 # risk-aversion of entropic penalty
                               # f = P_AC - (gamma/2)*|Z|^2 ; gamma=0 ->
                               # risk-neutral expected energy
    decompose_jumps=True,      # add the cloud-jump share to Result 3
)

# ----------------------------------------------------------------------
# 7. Clear-sky model
# ----------------------------------------------------------------------
CLEAR_SKY = dict(
    model="ineichen",          # "ineichen" (pvlib) | "simple" (built-in)
    linke_turbidity=3.0,       # used by "ineichen" fallback
)

# ----------------------------------------------------------------------
# 8. Output
# ----------------------------------------------------------------------
OUT = dict(
    results_dir="results",
    figures_dir="results/figures",
    verbose=True,
)
