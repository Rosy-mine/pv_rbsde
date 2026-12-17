# -*- coding: utf-8 -*-
"""
pv_rbsde -- data fetching.

Three ways to obtain hourly meteorological data:

1. NASA POWER (automatic, global coverage)
   https://power.larc.nasa.gov  -- hourly reanalysis/satellite data.
   Free, no API key. Works for China sites too.

2. Local CSV files (for China Meteorological Data Center downloads, or
   any measured data you already have). File per site:
       data/<site name>.csv
   columns (with header): datetime,GHI,T2M,WS2M
       datetime : "2014-01-01 00:00" (local time of the site)
       GHI      : W/m2 global horizontal irradiance
       T2M      : degC ambient temperature
       WS2M     : m/s wind speed

3. "demo": built-in synthetic weather (no network). Only for testing
   the pipeline; replace with real data before drawing conclusions.

NASA POWER API parameters used:
   ALLSKY_SFC_SW_DWN : GHI, W/m2 (hourly)
   T2M               : air temperature at 2 m, degC
   WS2M              : wind speed at 2 m, m/s
Times returned by the API are UTC; they are shifted to the site local
time zone.
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

POWER_API = "https://power.larc.nasa.gov/api/temporal/hourly/point"

#: model parameters used in the demo generator (rough climate values)
DEMO_PARAMS = dict(
    k_bar=0.55, kappa_k=0.8, sigma_k=0.25, jump_rate=0.015, jump_amp=-0.35,
    T_bar=18.0, T_amp=8.0, kappa_T=0.25, sigma_T=1.2,
    theta_v=3.0, kappa_v=0.4, sigma_v=1.5,
    rho_GT=0.6, rho_Gv=-0.1, rho_Tv=0.05,
)


def _retry_get(url, tries=8, timeout=90):
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                wait = 20.0 * (i + 1)
            else:
                wait = 8.0 * (i + 1)
            time.sleep(wait)
        except requests.RequestException:
            time.sleep(8.0 * (i + 1))
    raise RuntimeError(f"NASA POWER request failed after {tries} tries: {url}")


def fetch_nasa_power(site: dict, start_year: int, end_year: int) -> pd.DataFrame:
    """Download hourly GHI/T2M/WS2M for `site` over [start_year, end_year]."""
    params = "ALLSKY_SFC_SW_DWN,T2M,WS2M"
    url = (
        f"{POWER_API}?parameters={params}&community=RE"
        f"&longitude={site['lon']}&latitude={site['lat']}"
        f"&start={start_year}0101&end={end_year}1231&format=JSON"
    )
    print(f"[fetch] NASA POWER: {site['name']} ({site['lat']}, {site['lon']}) "
          f"{start_year}-{end_year}")
    resp = _retry_get(url)
    payload = resp.json()
    try:
        series = payload["properties"]["parameter"]
    except KeyError as exc:  # pragma: no cover
        raise RuntimeError("Unexpected NASA POWER response: " + str(payload)[:500]) from exc

    frames = []
    for var, alias in [("ALLSKY_SFC_SW_DWN", "GHI"), ("T2M", "T2M"), ("WS2M", "WS2M")]:
        d = series[var]
        rows = []
        for k, v in d.items():
            if isinstance(v, list):  # old API shape for some parameters
                v = v[0]
            rows.append((k, float(v)))
        s = pd.Series({k: v for k, v in rows}, dtype=float).sort_index()
        fmt = "%Y%m%dT%H" if "T" in str(s.index[0]) else "%Y%m%d%H"
        s.index = pd.to_datetime(s.index, format=fmt, utc=True)
        s.name = alias
        s = s.tz_convert("UTC")
        frames.append(s)

    df = pd.concat(frames, axis=1)
    df = df.replace(-999.0, np.nan)   # NASA POWER missing-value code
    df.index = df.index.tz_convert(site["tz"])
    df.index.name = "datetime"
    return df


def gen_demo_data(site: dict, start_year: int, end_year: int,
                  clear_cfg: dict | None = None) -> pd.DataFrame:
    """Synthetic hourly weather for pipeline testing (NOT for real results).

    GHI is generated as k_t * G_clear(t) with the *same* clear-sky model
    used by the calibration step, so the synthetic data are internally
    consistent (mean clearness index close to k_bar, not distorted by a
    model mismatch)."""
    from preprocess import clear_sky
    clear_cfg = clear_cfg or dict(model="ineichen", linke_turbidity=3.0)
    rng = np.random.default_rng(12345)
    p = DEMO_PARAMS
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31 23:00",
                          freq="1h", tz=site["tz"])
    n = len(dates)
    hour = dates.hour.values.astype(float)
    doy = dates.dayofyear.values.astype(float)

    # clear-sky irradiance from the same model used by `calibrate`
    df0 = pd.DataFrame({"GHI": 0.0, "T2M": 0.0, "WS2M": 0.0}, index=dates)
    g_clear = clear_sky(df0, site, clear_cfg["model"],
                        clear_cfg.get("linke_turbidity", 3.0)).to_numpy()

    # clearness index: AR(1)-like with downward jumps (clouds)
    k = np.empty(n); k[0] = p["k_bar"]
    for i in range(1, n):
        k[i] = p["k_bar"] + np.exp(-p["kappa_k"] * 1.0) * (k[i - 1] - p["k_bar"]) \
               + p["sigma_k"] * np.sqrt(max(k[i - 1], 0.0)) * rng.normal() * 0.2
        if rng.random() < p["jump_rate"]:
            k[i] += p["jump_amp"] * (0.5 + rng.random())
        k[i] = float(np.clip(k[i], 0.0, 1.4))
    ghi = g_clear * k
    ghi[g_clear <= 2.0] = 0.0

    # temperature: seasonal + diurnal mean-reverting
    t_bar = p["T_bar"] + 10.0 * np.cos(2.0 * np.pi * (doy - 200) / 365.0) \
            + p["T_amp"] * np.cos(2.0 * np.pi * (hour - 14.0) / 24.0)
    t2m = np.empty(n); t2m[0] = t_bar[0]
    for i in range(1, n):
        t2m[i] = t2m[i - 1] + p["kappa_T"] * (t_bar[i] - t2m[i - 1]) * 1.0 \
                 + p["sigma_T"] * rng.normal()
    t2m = np.clip(t2m, -30.0, 45.0)

    # wind: OU
    v = np.empty(n); v[0] = p["theta_v"]
    for i in range(1, n):
        v[i] = v[i - 1] + p["kappa_v"] * (p["theta_v"] - v[i - 1]) * 1.0 \
               + p["sigma_v"] * rng.normal()
    v = np.clip(v, 0.0, 20.0)

    df = pd.DataFrame({"GHI": ghi, "T2M": t2m, "WS2M": v}, index=dates)
    df.index.name = "datetime"
    return df


def load_local_csv(site: dict, csv_dir: str) -> pd.DataFrame:
    path = os.path.join(csv_dir, site["name"] + ".csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CSV file not found: {path}\n"
            f"Put a file named '{site['name']}.csv' with columns "
            f"datetime,GHI,T2M,WS2M into {csv_dir} (see README).")
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    if df.index.tz is None:
        df.index = df.index.tz_localize(site["tz"])
    df = df[["GHI", "T2M", "WS2M"]]
    df = df.sort_index()
    return df


def get_data(site: dict, data_cfg: dict) -> pd.DataFrame:
    src = data_cfg["source"].lower()
    if src == "nasa_power":
        cache_path = os.path.join(data_cfg["csv_dir"], site["name"] + ".csv")
        if os.path.exists(cache_path):
            print(f"[fetch] cached CSV: {cache_path}")
            df = load_local_csv(site, data_cfg["csv_dir"])
        else:
            df = fetch_nasa_power(site, data_cfg["start_year"], data_cfg["end_year"])
            os.makedirs(data_cfg["csv_dir"], exist_ok=True)
            df.reset_index().to_csv(cache_path, index=False)
            print(f"[fetch] cached to {cache_path}")
    elif src == "csv":
        df = load_local_csv(site, data_cfg["csv_dir"])
    elif src == "demo":
        df = gen_demo_data(site, data_cfg["start_year"], data_cfg["end_year"])
    else:  # pragma: no cover
        raise ValueError(f"unknown data source: {src}")
    df = df[["GHI", "T2M", "WS2M"]].astype(float)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


if __name__ == "__main__":
    # quick manual test:  python fetch_data.py
    import config
    site = config.SITES[config.MAIN_SITE_INDEX]
    df = get_data(site, config.DATA)
    print(df.head(5))
    print(df.describe())
