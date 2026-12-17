# -*- coding: utf-8 -*-
"""
pv_rbsde -- forward Euler-Maruyama simulation of the three-factor
meteorological model (Eqs. 2-4 of the paper).

Simulated state per path m and step n:
    k_n    clearness index  (G_n = k_n * G_clear(t_n))
    T_n    ambient temperature
    v_n    wind speed

Noise model: correlated Brownian increments with covariance Sigma
(Cholesky), plus a compound-Poisson jump J dN_t on the clearness index
(cloud shading / cloud enhancement).

For every simulated day, the G_clear(t) profile is computed from the
site's solar geometry (pvlib Ineichen-Perez, or the built-in model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocess import clear_sky


def _cholesky(corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    try:
        L = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        corr = corr + np.eye(3) * 1e-8
        L = np.linalg.cholesky(corr)
    return L


def _fourier_mean(times: pd.DatetimeIndex, coef: list) -> np.ndarray:
    """Evaluate the calibrated Fourier temperature mean T_bar(t)."""
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60.0
    doy = times.dayofyear.to_numpy()
    c = np.asarray(coef, dtype=float)
    A = np.column_stack([
        np.ones_like(hour),
        np.cos(2 * np.pi * hour / 24.0), np.sin(2 * np.pi * hour / 24.0),
        np.cos(4 * np.pi * hour / 24.0), np.sin(4 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * doy / 365.0), np.sin(2 * np.pi * doy / 365.0),
        np.cos(4 * np.pi * doy / 365.0), np.sin(4 * np.pi * doy / 365.0),
    ])
    return A @ c


class ForwardSDE:
    """Simulate the three-factor forward model over a set of days."""

    def __init__(self, calib: dict, site: dict, sim_cfg: dict, clear_cfg: dict):
        self.calib = calib
        self.site = site
        self.dt = sim_cfg["dt_h"] / 24.0          # days per step
        self.M = sim_cfg["M_paths"]
        self.seed = sim_cfg.get("seed", 42)
        self.rng = np.random.default_rng(self.seed)
        self.L = _cholesky(np.array(calib["correlation"]))
        irr = calib["irradiance"]
        self.k_bar = irr["k_bar"]
        self.kappa_k = irr["kappa_k"]
        self.sigma_k = irr["sigma_k"]
        self.J = irr.get("J", 0.0)
        self.lam = irr.get("lam", 0.0)
        tem = calib["temperature"]
        self.kappa_T = tem["kappa_T"]
        self.sigma_T = tem["sigma_T"]
        self.coef_T = tem.get("fourier", [18.0, 0, 0, 0, 0, 0, 0, 0, 0])
        win = calib["wind"]
        self.kappa_v = win["kappa_v"]
        self.theta_v = win["theta_v"]
        self.sigma_v = win["sigma_v"]
        self.g_clear_cache = {}

    def g_clear_day(self, day: pd.Timestamp, times: pd.DatetimeIndex) -> np.ndarray:
        """Clear-sky irradiance profile for the day, at sim resolution."""
        if day not in self.g_clear_cache:
            df = pd.DataFrame({"GHI": 0.0, "T2M": 0.0, "WS2M": 0.0}, index=times)
            gc = clear_sky(df, self.site, model="ineichen" if _has_pvlib() else "simple")
            self.g_clear_cache[day] = gc.to_numpy()
        return self.g_clear_cache[day]

    def simulate_day(self, day: pd.Timestamp) -> dict:
        """Simulate M paths for one day; return state arrays (M, N+1)."""
        N = int(round(24.0 / (self.dt * 24.0)))
        times = pd.date_range(day, periods=N + 1,
                              freq=pd.Timedelta(hours=self.dt * 24.0))
        g_clear = self.g_clear_day(day, times)
        t_bar = _fourier_mean(times, self.coef_T)

        # initial states: climatological means
        k0 = min(max(self.k_bar, 0.05), 1.0)
        t0 = float(np.mean(t_bar[:6])) if len(t_bar) else 18.0
        v0 = self.theta_v

        k = np.full((self.M, N + 1), k0, dtype=float)
        T = np.full((self.M, N + 1), t0, dtype=float)
        v = np.full((self.M, N + 1), v0, dtype=float)
        dW = np.zeros((self.M, N, 3), dtype=float)   # correlated increments

        for n in range(N):
            dW_n = self.L @ self.rng.normal(size=(3, self.M)) * np.sqrt(self.dt)
            dW[:, n, :] = dW_n.T

            # clearness index with state-dependent diffusion + jumps
            dk = self.kappa_k * (self.k_bar - k[:, n]) * self.dt \
                 + self.sigma_k * np.sqrt(np.maximum(k[:, n] * (1 - k[:, n]), 0.0)) \
                   * dW[:, n, 0]
            jumps = self.rng.poisson(self.lam * self.dt, size=self.M)
            dk = dk + self.J * jumps
            k[:, n + 1] = np.clip(k[:, n] + dk, 0.0, 1.5)

            # temperature
            dT = self.kappa_T * (t_bar[n] - T[:, n]) * self.dt + self.sigma_T * dW[:, n, 1]
            T[:, n + 1] = T[:, n] + dT

            # wind (OU)
            dv = self.kappa_v * (self.theta_v - v[:, n]) * self.dt + self.sigma_v * dW[:, n, 2]
            v[:, n + 1] = np.clip(v[:, n] + dv, 0.0, 25.0)

        G = k * g_clear[None, :]      # (M, N+1), W/m2
        # diffusion coefficients (per sqrt-day) and the noise Cholesky
        # factor, needed by the RBSDE solver for the gradient Z estimate
        return dict(k=k, T=T, v=v, G=G, dW=dW, g_clear=g_clear, times=times, N=N,
                    sigma=dict(k=self.sigma_k, T=self.sigma_T, v=self.sigma_v),
                    L=self.L)


def _has_pvlib():
    try:
        import pvlib  # noqa: F401
        return True
    except Exception:
        return False
