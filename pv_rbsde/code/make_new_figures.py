# -*- coding: utf-8 -*-
"""
pv_rbsde -- generate the modified figures (not inserted into the paper):

  fig1_daily_energy_line.png  : Fig. 1 histogram -> LINE plot of the daily
                                expected energy distribution
  fig3_uncertainty_decomposition_pie.png : Fig. 3 stacked bar -> PIE of the
                                Lhasa uncertainty shares
  fig6_multisite_pie.png      : Fig. 6 right panel -> one PIE per province
                                (Lhasa + 3 provinces, 2x2 grid)

Fig. 3 and Fig. 6 are read from results/summary.json (instant).
Fig. 1 needs the per-day Y0 series; the forward simulation + daily RBSDE
solve is re-run with the same configuration (M=3000, dt=0.25 h) and the
Y0 series is cached in figures_new/fig1_y0_cache.npz so later style
tweaks do not re-simulate. Mean / median / 95% band annotations are
taken from summary.json so they stay consistent with the paper text.

Usage
-----
    python make_new_figures.py                 # everything (fig1: M=3000)
    python make_new_figures.py --paths 1000    # faster first-time fig1
    python make_new_figures.py --skip-fig1     # pies only (fig1 from cache)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "axes.titlesize": 12, "figure.dpi": 150,
})

import config
from fetch_data import get_data
from preprocess import clean, clearness, calibrate
from forward_sde import ForwardSDE
from rbsde_lsmc import RBSDESSolver

COLORS = dict(G="#d62728", T="#ff7f0e", v="#2ca02c", jump="#9467bd", K="#1f77b4")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SUMMARY = os.path.join(RESULTS, "summary.json")
OUTDIR = os.path.join(RESULTS, "figures_new")


def load_summary() -> dict:
    with open(SUMMARY, encoding="utf-8") as f:
        return json.load(f)


def _pie_items(sh: dict, keep_zero=False):
    """(label, value, color) items from an uncertainty dict."""
    labels = ["Irradiance", "Temperature", "Wind speed", "Cloud jumps"]
    colors = [COLORS["G"], COLORS["T"], COLORS["v"], COLORS["jump"]]
    vals = [sh["G"], sh["T"], sh["v"], sh["jump"]]
    if keep_zero:
        return [(l, v, c) for l, v, c in zip(labels, vals, colors)]
    return [(l, v, c) for l, v, c in zip(labels, vals, colors) if v > 1e-9]


def _draw_pie(ax, items, r_out=1.18, fs=9.0, small_offset=14.0,
              small_extra=0.10, min_deg=10.0):
    """Seamless pie (no gaps, no white edges). Wedges <2% are drawn with a
    minimum visual angle so every color stays clearly visible, while the
    external labels keep the true percentage shares. Zero-valued items are
    kept for the legend but not drawn."""
    draw = [(l, v, c) for l, v, c in items if v > 1e-9]
    vals = [v for _, v, _ in draw]
    total = sum(vals)
    degs = [max(v / total * 360.0, min_deg) for v in vals]
    big = int(np.argmax(vals))
    degs[big] = 360.0 - sum(degs[:big]) - sum(degs[big + 1:])
    pseudo = np.asarray(degs) / 360.0
    small_idx = [k for k, (_, v, _) in enumerate(draw) if v * 100 < 2.0]
    wedges, _texts = ax.pie(
        pseudo, labels=None, colors=[c for _, _, c in draw],
        startangle=90, counterclock=False,
        wedgeprops=dict(edgecolor="none"))
    for i, (w, (_, v, c)) in enumerate(zip(wedges, draw)):
        ang = (w.theta1 + w.theta2) / 2
        small = v * 100 < 2.0
        if small:
            k = small_idx.index(i)
            da = small_offset if k % 2 == 0 else -small_offset
        else:
            da = 0.0
        rad = r_out + (small_extra if small else 0.0)
        x = np.cos(np.deg2rad(ang + da)) * rad
        y = np.sin(np.deg2rad(ang + da)) * rad
        ha = "left" if x > 0.3 else ("right" if x < -0.3 else "center")
        va = "bottom" if y > 0.3 else ("top" if y < -0.3 else "center")
        ax.text(x, y, f"{v*100:.2f}%", ha=ha, va=va, fontsize=fs, color=c)
        # leader line from the wedge edge to the external label,
        # colored like the wedge
        x1, y1 = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        x2, y2 = np.cos(np.deg2rad(ang + da)) * (rad - 0.05), \
                 np.sin(np.deg2rad(ang + da)) * (rad - 0.05)
        ax.plot([x1, x2], [y1, y2], color=c, lw=0.8, solid_capstyle="round")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    return wedges, [l for l, _, _ in items]


def fig3_pie(s: dict) -> None:
    """Lhasa uncertainty shares -> one pie chart (Cloud jumps kept in the
    legend at 0.0%)."""
    items = _pie_items(s, keep_zero=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    wedges, labels = _draw_pie(ax, items)
    ax.set_title("Uncertainty decomposition via the $Z$-process")
    handles = [Patch(facecolor=c,
                     label=(l if v > 1e-9 else f"{l} {v*100:.1f}%"))
               for l, v, c in items]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.04, 0.5),
              frameon=False)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig3_uncertainty_decomposition_pie.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig3-pie] -> {out}")


def fig6_pies(multi: dict, main: dict) -> None:
    """Left: mean-energy bar; right: one pie per site (Lhasa + 3 provinces,
    2x2 grid)."""
    names = list(multi.keys())
    E = {n: multi[n]["E_mean"] for n in names}
    shares = {n: multi[n]["shares"] for n in names}
    # append the main site (Lhasa); order = ascending mean energy
    names.append("Tibet (Lhasa)")
    E[names[-1]] = main["result1"]["mean"]
    shares[names[-1]] = main["result3"]

    fig = plt.figure(figsize=(12.8, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1],
                          height_ratios=[1, 1])
    ax1 = fig.add_subplot(gs[:, 0])
    pie_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
                fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]

    ax1.bar(names, [E[n] for n in names], color="#4C72B0", alpha=0.85)
    ax1.set_ylabel("Mean daily energy (kWh)")
    ax1.set_title("Mean daily output by site")
    ax1.tick_params(axis="x", rotation=20)
    for i, n in enumerate(names):
        ax1.text(i, E[n], f"{E[n]:.3f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, max(E.values()) * 1.15)

    legend_handles, legend_labels = None, None
    for k, n in enumerate(names):
        items = _pie_items(shares[n])
        wedges, labels = _draw_pie(pie_axes[k], items, r_out=1.13, fs=7.0,
                                   small_offset=12.0)
        pie_axes[k].set_title(n, fontsize=11)
        if k == 0:
            legend_handles, legend_labels = wedges, labels
    all_items = _pie_items(shares[names[0]], keep_zero=True)
    handles = [Patch(facecolor=c,
                     label=(l if v > 1e-9 else f"{l} {v*100:.1f}%"))
               for l, v, c in all_items]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.56, -0.01), frameon=False)
    fig.suptitle("Uncertainty decomposition by site", fontsize=13, y=0.99)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig6_multisite_pie.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig6-pies] -> {out}")


def fig1_line(args, site: dict, data_cfg: dict) -> None:
    """Re-run the daily RBSDE solve (cached) and plot Y0 as a line plot."""
    cache = os.path.join(OUTDIR, "fig1_y0_cache.npz")
    if not args.skip_fig1 and os.path.exists(cache) and not args.force:
        print("[fig1-line] using cached Y0 series")
        Y = np.load(cache)["Y0"]
    else:
        print(f"[fig1-line] simulating {site['name']} "
              f"(M={args.paths}, dt={config.SIM['dt_h']} h) ...")
        raw = get_data(site, data_cfg)
        df = clean(raw, site["tz"])
        df = clearness(df, site, config.CLEAR_SKY)
        calib = calibrate(df, data_cfg["resolution_h"], config)

        sim_cfg = dict(config.SIM)
        if args.paths:
            sim_cfg["M_paths"] = args.paths
        fwd = ForwardSDE(calib, site, sim_cfg, config.CLEAR_SKY)
        solver = RBSDESSolver(config.SYSTEM, config.LSMC)

        sims, days = [], []
        for year in config.SIM["sim_years"]:
            year_days = pd.date_range(f"{year}-01-01", f"{year}-12-31",
                                      freq="1D")
            for d in year_days:
                sims.append(fwd.simulate_day(d))
                days.append(d)
        ISR = config.SYSTEM["ISR"]
        lam = calib["irradiance"]["lam"]
        J = calib["irradiance"]["J"]
        agg = solver.solve_days(sims, ISR, lam, J)
        Y = np.asarray(agg["Y0_days"], float)
        os.makedirs(OUTDIR, exist_ok=True)
        np.savez(cache, Y0=Y)

    # statistics from summary.json so annotations match the paper text
    s = load_summary()["main_site"]["result1"]
    mean, med = s["mean"], s["median"]
    lo, hi = s["q025"], s["q975"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    counts, edges = np.histogram(Y, bins=30)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.plot(centers, counts, "o-", color="#4C72B0", lw=1.6, ms=4.5,
            mfc="#4C72B0", label="daily energy distribution")
    ax.axvline(mean, color="k", ls="--", lw=1.4,
               label=f"mean = {mean:.3f} kWh")
    ax.axvline(med, color="k", ls="-.", lw=1.5,
               label=f"median = {med:.3f} kWh")
    ax.axvline(lo, color="k", ls=":", lw=1.0)
    ax.axvline(hi, color="k", ls=":", lw=1.0,
               label=f"95% band [{lo:.3f}, {hi:.3f}]")
    ax.set_xlabel("Expected daily deliverable energy (kWh)")
    ax.set_ylabel("Number of days")
    ax.set_title("Daily PV energy output under stochastic meteorology (RBSDE)")
    ax.set_xlim(0, 1.18)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig1_daily_energy_line.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig1-line] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=3000)
    ap.add_argument("--skip-fig1", action="store_true",
                    help="reuse the cached Y0 series (or skip)")
    ap.add_argument("--force", action="store_true",
                    help="re-simulate even if the Y0 cache exists")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    summary = load_summary()

    fig3_pie(summary["main_site"]["result3"])
    fig6_pies(summary["multisite"], summary["main_site"])
    if not args.skip_fig1:
        fig1_line(args, config.SITES[0], config.DATA)
    else:
        print("[fig1-line] skipped")


if __name__ == "__main__":
    sys.exit(main())
