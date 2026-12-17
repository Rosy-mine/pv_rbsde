# -*- coding: utf-8 -*-
"""
pv_rbsde -- preprocessing and SDE parameter calibration.

Steps
-----
1. clean()        : remove missing codes, interpolate gaps, filter outliers
2. clear_sky()    : compute the clear-sky irradiance G_clear (pvlib
                    Ineichen-Perez, or a built-in simple model)
3. clearness()    : k_t = GHI / G_clear (daylight hours only)
4. calibrate()    : estimate the parameters of the three forward SDEs and
                    the correlation matrix from the data

Forward SDEs (Eqs. 2-4 of the paper)
------------------------------------
  dk_t     = kappa_k (k_bar - k_t) dt + sigma_k sqrt(k_t(1-k_t)) dW^G_t + J dN_t
  dT_amb_t = kappa_T (T_bar(t) - T_amb_t) dt + sigma_T dW^T_t
  dv_t     = kappa_v (theta_v - v_t) dt + sigma_v dW^v_t

Calibration methods
-------------------
  kappa_k, k_bar : OLS on the discretized mean-reverting equation of k_t
  sigma_k        : std of the diffusion residuals (jump days excluded)
  J, lambda      : threshold-based jump detection on the k_t increments
  kappa_T, sigma_T : OLS on the discretized equation around the fitted
                     diurnal/seasonal mean T_bar(t) (Fourier series)
  kappa_v, theta_v, sigma_v : exact MLE of the discretized Ornstein-
                     Uhlenbeck process (AR(1) fit)
  Sigma           : Pearson correlation of the standardized residuals
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

try:
    import pvlib
    HAS_PVLIB = True
except Exception:                      # pragma: no cover
    HAS_PVLIB = False


# ----------------------------------------------------------------------
# cleaning
# ----------------------------------------------------------------------
def clean(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # physically plausible bounds
    bounds = dict(GHI=(-5.0, 1500.0), T2M=(-60.0, 60.0), WS2M=(0.0, 50.0))
    for col, (lo, hi) in bounds.items():
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    df["GHI"] = df["GHI"].clip(lower=0.0)
    # interpolate small gaps (<= 6 h), keep longer gaps as NaN
    df = df.interpolate(limit=6, limit_direction="both")
    return df


# ----------------------------------------------------------------------
# clear-sky irradiance
# ----------------------------------------------------------------------
def clear_sky(df: pd.DataFrame, site: dict, model: str = "ineichen",
              linke_turbidity: float = 3.0) -> pd.Series:
    if model == "ineichen" and HAS_PVLIB:
        loc = pvlib.location.Location(site["lat"], site["lon"], site["tz"],
                                      altitude=site.get("elev", 0.0))
        times = df.index
        sp = loc.get_solarposition(times)
        zen = sp["apparent_zenith"]
        am_rel = pvlib.atmosphere.get_relative_airmass(zen)
        am_abs = pvlib.atmosphere.get_absolute_airmass(am_rel,
                                                       pressure=pvlib.atmosphere.alt2pres(
                                                           site.get("elev", 0.0)))
        cs = pvlib.clearsky.ineichen(zen, am_abs, linke_turbidity,
                                     altitude=site.get("elev", 0.0))
        return cs["ghi"]
    # built-in simple model: extraterrestrial x zenith-angle power law
    doy = df.index.dayofyear.to_numpy()
    hour = df.index.hour.to_numpy() + df.index.minute.to_numpy() / 60.0
    decl = 23.45 * np.pi / 180.0 * np.sin(2 * np.pi * (284 + doy) / 365.0)
    lat = np.radians(site["lat"])
    ha = np.radians(15.0 * (hour - 12.0))
    cosz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cosz = np.clip(cosz, 0.0, None)
    g_ext = 1367.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0))
    tau = 0.75                       # crude broadband transmittance
    m = 1.0 / np.maximum(cosz, 0.05)  # air mass (flat earth approx)
    g_clear = g_ext * cosz * tau ** m
    return pd.Series(g_clear, index=df.index)


# ----------------------------------------------------------------------
# clearness index
# ----------------------------------------------------------------------
def clearness(df: pd.DataFrame, site: dict, clear_cfg: dict) -> pd.DataFrame:
    g_clear = clear_sky(df, site, clear_cfg.get("model", "ineichen"),
                        clear_cfg.get("linke_turbidity", 3.0))
    out = df.copy()
    out["G_clear"] = g_clear
    out["k_t"] = out["GHI"] / g_clear.replace(0.0, np.nan)
    # keep daylight hours only (solar elevation > 10 deg) for calibration
    if HAS_PVLIB:
        loc = pvlib.location.Location(site["lat"], site["lon"], site["tz"])
        zen = loc.get_solarposition(out.index)["apparent_zenith"]
        out = out.loc[zen < 80.0]
    return out


# ----------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------
def _fit_mean_reversion(dx: np.ndarray, x: np.ndarray, dt_h: float):
    """OLS for dx = kappa (x_bar - x) dt + eps  ->  kappa, x_bar, sigma."""
    dt = dt_h / 24.0
    y = dx / dt
    a = np.column_stack([np.ones_like(x), -x])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    x_bar = coef[0]
    kappa = coef[1]
    resid = y - (coef[0] - coef[1] * x)
    sigma = float(np.std(resid))
    return kappa, x_bar, sigma


def _fit_ou_mle(x: np.ndarray, dt_h: float) -> dict:
    """Exact MLE of dX = kappa(theta - X)dt + sigma dW from discrete data."""
    dt = dt_h / 24.0
    x_prev = x[:-1]
    x_next = x[1:]
    a = np.column_stack([np.ones_like(x_prev), x_prev])
    coef, *_ = np.linalg.lstsq(a, x_next, rcond=None)
    alpha, beta = coef[0], coef[1]
    resid = x_next - (alpha + beta * x_prev)
    if beta >= 1.0:                # non-stationary path: fall back
        beta = 0.99
    kappa = -np.log(max(beta, 1e-6)) / dt
    theta = alpha / (1.0 - beta)
    var_eps = np.var(resid, ddof=2)
    sigma = np.sqrt(var_eps * 2.0 * kappa / (1.0 - beta ** 2))
    return dict(kappa=kappa, theta=theta, sigma=sigma)


def _detect_jumps(dk: np.ndarray, sigma_k: float, dt_h: float):
    """Threshold-based cloud-jump detection on clearness-index increments."""
    dt = dt_h / 24.0
    thr = 3.0 * sigma_k * np.sqrt(dt)
    idx = np.where(np.abs(dk) > thr)[0]
    if len(idx) == 0:
        return dict(J=0.0, lam=0.0, jump_idx=[])
    J = float(np.mean(dk[idx]))
    lam = len(idx) / (len(dk) * dt)   # events per hour
    return dict(J=J, lam=lam, jump_idx=idx)


def calibrate(df: pd.DataFrame, dt_h: float = 1.0, config=None) -> dict:
    dt = dt_h / 24.0
    site_df = df.dropna(subset=["k_t", "T2M", "WS2M"]).copy()

    # ---- irradiance: clearness index ----
    k = site_df["k_t"].to_numpy()
    k_bar = float(np.mean(k))
    kappa_k, _, sigma_k0 = _fit_mean_reversion(np.diff(k), k[:-1], dt_h)
    dk = np.diff(k)
    j = _detect_jumps(dk, sigma_k0, dt_h)
    jump_mask = np.zeros(len(dk), dtype=bool)
    if j["jump_idx"]:
        jump_mask[j["jump_idx"]] = True
    # re-estimate diffusion volatility excluding jump steps
    resid = dk - kappa_k * (k_bar - k[:-1]) * dt
    sigma_k = float(np.std(resid[~jump_mask]) / np.sqrt(dt))

    # ---- temperature ----
    t = site_df["T2M"].to_numpy()
    t_dt = site_df.index
    hour = t_dt.hour.to_numpy() + t_dt.minute.to_numpy() / 60.0
    doy = t_dt.dayofyear.to_numpy()
    # Fourier basis: diurnal (1st,2nd harmonics) + annual (1st,2nd)
    A = np.column_stack([
        np.ones_like(hour),
        np.cos(2 * np.pi * hour / 24.0), np.sin(2 * np.pi * hour / 24.0),
        np.cos(4 * np.pi * hour / 24.0), np.sin(4 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * doy / 365.0), np.sin(2 * np.pi * doy / 365.0),
        np.cos(4 * np.pi * doy / 365.0), np.sin(4 * np.pi * doy / 365.0),
    ])
    coef_t, *_ = np.linalg.lstsq(A, t, rcond=None)
    t_bar = A @ coef_t
    kappa_T, _, _ = _fit_mean_reversion(np.diff(t), t[:-1], dt_h)
    resid_t = np.diff(t) - kappa_T * (t_bar[:-1] - t[:-1]) * dt
    sigma_T = float(np.std(resid_t) / np.sqrt(dt))

    # ---- wind: OU MLE ----
    v = site_df["WS2M"].to_numpy()
    ou = _fit_ou_mle(v, dt_h)

    # ---- correlation of standardized residuals ----
    r = pd.DataFrame(index=site_df.index[:-1])
    r["G"] = (dk - kappa_k * (k_bar - k[:-1]) * dt) / (sigma_k * np.sqrt(dt))
    r["T"] = (np.diff(t) - kappa_T * (t_bar[:-1] - t[:-1]) * dt) / (sigma_T * np.sqrt(dt))
    r["v"] = (np.diff(v) - ou["kappa"] * (ou["theta"] - v[:-1]) * dt) / (ou["sigma"] * np.sqrt(dt))
    r.loc[jump_mask, "G"] = np.nan     # exclude jump steps
    r = r.dropna()
    corr = r.corr().values
    # force positive-definiteness
    eig = np.linalg.eigvalsh(corr)
    if eig[0] <= 0:
        corr += np.eye(3) * (1e-8 - eig[0])

    params = dict(
        irradiance=dict(k_bar=k_bar, kappa_k=kappa_k, sigma_k=sigma_k,
                        J=j["J"], lam=j["lam"], n_jumps=int(jump_mask.sum())),
        temperature=dict(kappa_T=kappa_T, sigma_T=sigma_T,
                         fourier=list(coef_t), T_bar_mean=float(np.mean(t_bar))),
        wind=dict(kappa_v=ou["kappa"], theta_v=ou["theta"], sigma_v=ou["sigma"]),
        correlation=corr.tolist(),
        n_hours=int(len(site_df)),
        dt_h=dt_h,
    )
    return params


def save_params(params: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)


def load_params(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import config
    from fetch_data import get_data
    site = config.SITES[config.MAIN_SITE_INDEX]
    raw = get_data(site, config.DATA)
    df = clean(raw, site["tz"])
    df = clearness(df, site, config.CLEAR_SKY)
    p = calibrate(df, config.DATA["resolution_h"], config)
    print(json.dumps(p, indent=2))
