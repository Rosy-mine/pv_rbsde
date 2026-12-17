# -*- coding: utf-8 -*-
"""
pv_rbsde -- end-to-end pipeline.

Usage
-----
    python run_pipeline.py                 # full run on the main site
    python run_pipeline.py --source demo   # synthetic test data (offline)
    python run_pipeline.py --site 0 --years 2019 --paths 1000 --fast
    python run_pipeline.py --skip-fig4 --skip-fig5 --skip-fig6

Outputs
-------
    results/figures/fig1_daily_energy.png
    results/figures/fig2_clipping_loss.png
    results/figures/fig3_uncertainty_decomposition.png
    results/figures/fig4_benchmark.png
    results/figures/fig5_isr_sensitivity.png
    results/figures/fig6_multisite.png
    results/params_<site>.json
    results/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import config
from fetch_data import get_data
from preprocess import clean, clearness, calibrate, save_params
from forward_sde import ForwardSDE
from rbsde_lsmc import RBSDESSolver, PVPhysics
from analysis import (fig1_energy_distribution, fig2_clipping_loss,
                      fig3_uncertainty_decomposition, fig4_benchmark,
                      fig5_isr_sensitivity, fig6_multisite)


def ensure_dirs():
    for d in (config.OUT["results_dir"], config.OUT["figures_dir"]):
        os.makedirs(d, exist_ok=True)


def run_main_site(site, data_cfg, args) -> dict:
    print(f"\n===== Main site: {site['name']} =====")
    raw = get_data(site, data_cfg)
    df = clean(raw, site["tz"])
    df = clearness(df, site, config.CLEAR_SKY)
    calib = calibrate(df, data_cfg["resolution_h"], config)
    save_params(calib, os.path.join(config.OUT["results_dir"],
                                     f"params_{site['name']}.json"))
    print("Calibrated SDE parameters:")
    print(json.dumps({k: v for k, v in calib.items() if k != "correlation"},
                     indent=2))
    print("Correlation matrix:\n", np.array(calib["correlation"]))

    # --- forward simulation + daily RBSDE over the chosen years ---
    sim_cfg = dict(config.SIM)
    if args.paths:
        sim_cfg["M_paths"] = args.paths
    fwd = ForwardSDE(calib, site, sim_cfg, config.CLEAR_SKY)
    solver = RBSDESSolver(config.SYSTEM, config.LSMC)

    sims, days = [], []
    for year in config.SIM["sim_years"]:
        year_days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="1D")
        if args.fast:
            year_days = year_days[::4]     # every 4th day for quick checks
        for d in year_days:
            sims.append(fwd.simulate_day(d))
            days.append(d)
    print(f"[solve] {len(sims)} daily RBSDE problems "
          f"(M={sim_cfg['M_paths']} paths, dt={config.SIM['dt_h']} h) ...")

    ISR = config.SYSTEM["ISR"]
    lam = calib["irradiance"]["lam"]
    J = calib["irradiance"]["J"]
    agg = solver.solve_days(sims, ISR, lam, J)
    # day_index must be timezone-aware to reindex against the tz-aware
    # det_daily series (otherwise every day maps to NaN and fig4's RMSE/CRPS
    # become NaN)
    day_index = pd.DatetimeIndex(days).tz_localize(site["tz"])

    # --- Result 1-3 ---
    r1 = fig1_energy_distribution(agg, day_index, config.OUT["figures_dir"])
    r2 = fig2_clipping_loss(agg, config.OUT["figures_dir"])
    r3 = fig3_uncertainty_decomposition(agg, config.OUT["figures_dir"])
    print(f"Result 1: {r1}")
    print("Result 2: ", r2)
    print("Result 3: ", {k: round(v, 4) for k, v in r3.items()})

    # --- Result 4: deterministic benchmark (Paiva-style) ---
    if not args.skip_fig4:
        ph = solver.physics
        det = df["GHI"].to_numpy(); t_amb = df["T2M"].to_numpy(); v = df["WS2M"].to_numpy()
        det_df = pd.DataFrame({"GHI": det, "T2M": t_amb, "WS2M": v}, index=df.index)
        det_daily = det_df.resample("1D").apply(
            lambda x: ph.deliverable_energy(
                x["GHI"].to_numpy().reshape(1, -1) if len(x) else np.zeros((1, 1)),
                x["T2M"].to_numpy().reshape(1, -1) if len(x) else np.zeros((1, 1)),
                x["WS2M"].to_numpy().reshape(1, -1) if len(x) else np.zeros((1, 1)),
                config.DATA["resolution_h"] / 24.0, ISR)[0])
        det_daily = det_daily.reindex(day_index).to_numpy()
        # ensemble forecast per day = the simulated path energies of that day
        ens = np.array([s_["E_path"] for s_ in
                        [solver.solve_day(s, ISR, lam, J) for s in sims]])
        r4 = fig4_benchmark(det_daily, agg["Y0_days"], ens,
                            config.OUT["figures_dir"])
        print("Result 4: ", r4)
    else:
        r4 = None

    # --- Result 5: ISR sensitivity ---
    if not args.skip_fig5:
        r5 = fig5_isr_sensitivity(solver, sims, lam, J, config.SYSTEM,
                                  config.ECON, config.OUT["figures_dir"])
        print("Result 5: ISR sweep written")
    else:
        r5 = None

    return dict(site=site["name"], calib=calib, agg=agg, r1=r1, r2=r2,
                r3=r3, r4=r4, r5=r5, n_days=len(sims))


def run_multisite(args) -> dict:
    print("\n===== Multi-province comparison =====")
    results = {}
    sim_cfg = dict(config.SIM)
    if args.paths:
        sim_cfg["M_paths"] = args.paths
    if args.fast:
        sim_cfg["M_paths"] = min(sim_cfg["M_paths"], 800)
    for idx, site in enumerate(config.SITES):
        if idx == config.MAIN_SITE_INDEX and not args.force:
            continue
        raw = get_data(site, config.DATA)
        df = clean(raw, site["tz"])
        df = clearness(df, site, config.CLEAR_SKY)
        calib = calibrate(df, config.DATA["resolution_h"], config)
        save_params(calib, os.path.join(config.OUT["results_dir"],
                                        f"params_{site['name']}.json"))
        fwd = ForwardSDE(calib, site, sim_cfg, config.CLEAR_SKY)
        solver = RBSDESSolver(config.SYSTEM, config.LSMC)
        sims = []
        for year in config.SIM["sim_years"]:
            for d in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="1D")[::8]:
                sims.append(fwd.simulate_day(d))
        agg = solver.solve_days(sims, config.SYSTEM["ISR"],
                                calib["irradiance"]["lam"],
                                calib["irradiance"]["J"])
        results[site["name"]] = dict(E_mean=agg["E_mean"], shares=agg["shares"])
        print(f"  {site['name']}: E_mean = {agg['E_mean']:.2f} kWh/day, "
              f"shares = { {k: round(v, 3) for k, v in agg['shares'].items()} }")
    if not args.skip_fig6:
        fig6_multisite(results, config.OUT["figures_dir"])
    return results


def main():
    ap = argparse.ArgumentParser(description="pv_rbsde pipeline")
    ap.add_argument("--source", choices=["nasa_power", "csv", "demo"], default=None)
    ap.add_argument("--site", type=int, default=config.MAIN_SITE_INDEX)
    ap.add_argument("--paths", type=int, default=None)
    ap.add_argument("--fast", action="store_true",
                    help="subsample days / paths for quick tests")
    ap.add_argument("--skip-fig4", action="store_true")
    ap.add_argument("--skip-fig5", action="store_true")
    ap.add_argument("--skip-fig6", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="also solve the main site inside the multi-site run")
    args = ap.parse_args()

    if args.source:
        config.DATA["source"] = args.source
    ensure_dirs()

    main_res = run_main_site(config.SITES[args.site], config.DATA, args)
    multi = run_multisite(args)

    summary = dict(updated_at=datetime.now().isoformat(timespec="seconds"),
                   config=dict(data=config.DATA, system={k: v for k, v in config.SYSTEM.items()
                                                         if k != "inverter_eta"},
                               lsmc=config.LSMC, sim=config.SIM),
                   main_site=main_res["r1"] and dict(site=main_res["site"],
                                                     result1=main_res["r1"],
                                                     result2=main_res["r2"],
                                                     result3=main_res["r3"],
                                                     result4=main_res["r4"],
                                                     result5=main_res["r5"]),
                   multisite={k: dict(E_mean=v["E_mean"], shares=v["shares"])
                              for k, v in multi.items()})
    with open(os.path.join(config.OUT["results_dir"], "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nAll outputs written to:", config.OUT["results_dir"])


if __name__ == "__main__":
    main()
