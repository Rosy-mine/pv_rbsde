# -*- coding: utf-8 -*-
"""
pv_rbsde -- results analysis: the six figures/tables of the paper
(Section "Simulation results").

  Fig. 1  Distribution of daily/annual expected energy + CI
  Fig. 2  Distribution of clipped-energy loss K_T: mean / VaR(95%) / CVaR
  Fig. 3  Uncertainty decomposition (G, T, v, cloud-jump shares)
  Fig. 4  Benchmark vs deterministic simulation (RMSE / CRPS / coverage)
  Fig. 5  ISR sensitivity: expected energy, clipping loss, risk-adjusted LCOE
  Fig. 6  Multi-province comparison
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "axes.titlesize": 12, "figure.dpi": 150,
})

COLORS = dict(G="#d62728", T="#ff7f0e", v="#2ca02c", jump="#9467bd", K="#1f77b4")


def _q(x, p):
    return float(np.nanpercentile(x, 100 * p))


def fig1_energy_distribution(agg, days: pd.DatetimeIndex, outdir: str):
    """Daily expected energy histogram + mean/median/95% band."""
    Y = agg["Y0_days"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(Y, bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
    mean, med = Y.mean(), np.median(Y)
    lo, hi = _q(Y, 0.025), _q(Y, 0.975)
    ax.axvline(mean, color="k", ls="--", lw=1.4, label=f"mean = {mean:.2f} kWh")
    ax.axvline(lo, color="k", ls=":", lw=1.0)
    ax.axvline(hi, color="k", ls=":", lw=1.0,
               label=f"95% band [{lo:.2f}, {hi:.2f}]")
    ax.set_xlabel("Expected daily deliverable energy (kWh)")
    ax.set_ylabel("Number of days")
    ax.set_title("Daily PV energy output under stochastic meteorology (RBSDE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_daily_energy.png"))
    plt.close(fig)
    return dict(days=int(len(Y)), mean=float(mean), median=float(med),
                q025=float(lo), q975=float(hi))


def fig2_clipping_loss(agg, outdir: str):
    """Clipped-energy distribution: mean, VaR(95%), CVaR(95%)."""
    K = agg["K_all"]
    var95 = _q(K, 0.95)
    cvar95 = float(np.mean(K[K >= var95])) if np.any(K >= var95) else 0.0
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(K, bins=40, color=COLORS["K"], edgecolor="white", alpha=0.85)
    ax.axvline(K.mean(), color="k", ls="--", lw=1.4,
               label=f"mean = {K.mean():.3f} kWh")
    ax.axvline(var95, color="r", ls=":", lw=1.4,
               label=f"VaR(95%) = {var95:.3f} kWh")
    ax.axvline(cvar95, color="m", ls="-.", lw=1.2,
               label=f"CVaR(95%) = {cvar95:.3f} kWh")
    ax.set_xlabel("Clipped energy loss $K_T$ (kWh/day)")
    ax.set_ylabel("Path count")
    ax.set_title("Stochastic inverter-clipping loss from the reflected term")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_clipping_loss.png"))
    plt.close(fig)
    stat = pd.DataFrame({"metric": ["mean", "median", "VaR(95%)", "CVaR(95%)"],
                         "kWh": [K.mean(), np.median(K), var95, cvar95]})
    stat.to_csv(os.path.join(outdir, "table_clipping.csv"), index=False)
    return stat.to_dict("records")


def fig3_uncertainty_decomposition(agg, outdir: str):
    """Stacked-bar of uncertainty shares (G, T, v, jump)."""
    s = agg["shares"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    labels = ["Irradiance\n(diffusion)", "Temperature", "Wind speed", "Cloud\njumps"]
    vals = [s["G"], s["T"], s["v"], s["jump"]]
    colors = [COLORS["G"], COLORS["T"], COLORS["v"], COLORS["jump"]]
    ax.bar([0], [vals[0]], color=colors[0], label=f"Irradiance {vals[0]*100:.1f}%")
    bottom = vals[0]
    for lab, val, col in zip(labels[1:], vals[1:], colors[1:]):
        ax.bar([0], [val], bottom=[bottom], color=col,
               label=f"{lab} {val*100:.1f}%")
        bottom += val
    ax.set_ylim(0, 1)
    ax.set_ylabel("Contribution share of $\\mathbb{E}\\int_0^T Z_i^2\\,ds$")
    ax.set_xticks([0]); ax.set_xticklabels(["PV output uncertainty"])
    ax.legend(loc="lower right")
    ax.set_title("Uncertainty decomposition via the $Z$-process")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_uncertainty_decomposition.png"))
    plt.close(fig)
    return s


def fig4_benchmark(det_energy: np.ndarray, rbsde_energy: np.ndarray,
                   ensemble: np.ndarray, outdir: str):
    """Benchmark RBSDE vs deterministic simulation (Paiva-style)."""
    from scipy.stats import norm

    det = np.asarray(det_energy, float)
    y = np.asarray(rbsde_energy, float)
    ens = np.asarray(ensemble, float)              # (n_days, M_paths)
    rmse = float(np.sqrt(np.mean((det - y) ** 2)))
    # CRPS (ensemble forecast vs deterministic 'truth')
    def crps(ens_day, truth):
        s = ens_day.std()
        m = ens_day.mean()
        return s * (ens_day.shape[0] / (ens_day.shape[0] + 1)) * (
            (truth - m) / s * (2 * norm.cdf((truth - m) / s) - 1)
            + 2 * norm.pdf((truth - m) / s)
            - (1 / np.sqrt(np.pi)))
    crps_vals = [crps(e, t) for e, t in zip(ens, det)]
    crps_mean = float(np.mean(crps_vals))
    lo = np.percentile(ens, 2.5, axis=1); hi = np.percentile(ens, 97.5, axis=1)
    coverage = float(np.mean((det >= lo) & (det <= hi)))

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.scatter(det, y, s=14, alpha=0.55, color="#1f77b4")
    lims = [min(det.min(), y.min()) - 0.5, max(det.max(), y.max()) + 0.5]
    ax.plot(lims, lims, "k--", lw=1.2, label="1:1 line")
    ax.set_xlabel("Deterministic energy (kWh/day, Paiva-style)")
    ax.set_ylabel("RBSDE expected energy (kWh/day)")
    ax.set_title(f"RMSE = {rmse:.3f} kWh  |  CRPS = {crps_mean:.3f}  |  "
                 f"coverage = {coverage*100:.1f}%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig4_benchmark.png"))
    plt.close(fig)
    pd.DataFrame({"rmse": [rmse], "crps": [crps_mean],
                  "coverage": [coverage]}).to_csv(
        os.path.join(outdir, "table_benchmark.csv"), index=False)
    return dict(rmse=rmse, crps=crps_mean, coverage=coverage)


def lcoe(annual_energy_kwh: float, P_PV_nom_kW: float, econ: dict) -> float:
    """Levelised cost of energy, Paiva et al. (2017) style (US$/kWh)."""
    c_gen = econ["module_cost_usd_per_kWp"] + econ["bos_cost_usd_per_kWp"]
    c_inv = econ["inverter_cost_usd_per_kW"]
    II = (P_PV_nom_kW * c_gen + P_PV_nom_kW * c_inv) * (1 + econ["implementation_pct"])
    r = econ["discount_rate"]
    years = econ["lifetime_years"]
    nC = nE = 0.0
    for t in range(years + 1):
        Ct = (II if t == 0 else 0.0) + econ["om_pct"] * II
        if t == econ["inverter_exchange_year"]:
            Ct += P_PV_nom_kW * c_inv
        Et = annual_energy_kwh * (1 - econ["degradation_per_year"]) ** t
        nC += Ct / (1 + r) ** t
        nE += Et / (1 + r) ** t
    return nC / nE


def fig5_isr_sensitivity(solvers, sims, lam, J, sys, econ, outdir: str):
    """Sweep ISR; plot expected energy, clipping loss and risk-adjusted LCOE."""
    isrs = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    E = []; K = []; L = []
    for rs in isrs:
        agg = solvers.solve_days(sims, rs, lam, J)
        E.append(agg["E_mean"]); K.append(agg["K_mean"])
        annual_kwh = agg["E_mean"] * 365.0
        L.append(lcoe(annual_kwh, solvers.physics.P_PV_nom, econ))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(isrs, E, "o-", color="#1f77b4")
    axes[0].set_xlabel("ISR $R_S$"); axes[0].set_ylabel("Expected energy (kWh/day)")
    axes[1].plot(isrs, K, "o-", color=COLORS["K"])
    axes[1].set_xlabel("ISR $R_S$"); axes[1].set_ylabel("Mean clipping loss (kWh/day)")
    axes[2].plot(isrs, L, "o-", color="#d62728")
    axes[2].set_xlabel("ISR $R_S$"); axes[2].set_ylabel("LCOE (US\$/kWh)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("ISR sensitivity analysis (risk-adjusted LCOE)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig5_isr_sensitivity.png"))
    plt.close(fig)
    return dict(isr=isrs, energy=E, clipping=K, lcoe=L)


def fig6_multisite(results: dict, outdir: str):
    """Grouped bar: mean daily energy + uncertainty shares per province."""
    names = list(results.keys())
    E = [results[n]["E_mean"] for n in names]
    sG = [results[n]["shares"]["G"] for n in names]
    sT = [results[n]["shares"]["T"] for n in names]
    sv = [results[n]["shares"]["v"] for n in names]
    sJ = [results[n]["shares"]["jump"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax1.bar(names, E, color="#4C72B0", alpha=0.85)
    ax1.set_ylabel("Mean daily energy (kWh)")
    ax1.set_title("Multi-province mean output")
    ax1.tick_params(axis="x", rotation=20)
    width = 0.2
    x = np.arange(len(names))
    for vals, col, lab in [(sG, COLORS["G"], "Irradiance"), (sT, COLORS["T"], "Temp."),
                           (sv, COLORS["v"], "Wind"), (sJ, COLORS["jump"], "Cloud jump")]:
        ax2.bar(x, vals, width, label=lab, color=col)
        x = x + width
    ax2.set_xticks(np.arange(len(names)) + 0.3)
    ax2.set_xticklabels(names, rotation=20)
    ax2.set_ylabel("Uncertainty share")
    ax2.set_title("Multi-province uncertainty decomposition")
    ax2.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig6_multisite.png"))
    plt.close(fig)
