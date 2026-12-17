# -*- coding: utf-8 -*-
"""Export the data behind every figure/table of the RBSDE paper.

The script re-solves the main-site daily RBSDE with the exact settings of
config.py (M = 3000 paths, dt = 0.25 h, simulation year 2019) and writes
tidy CSV tables plus a compact npz archive to results/tables/.  It also
builds results/rbsde.sqlite with one table per paper artefact.

Run from the repository root:

    python code/export_figure_data.py            # full 365 days
    python code/export_figure_data.py --days 5   # quick check

The reference numbers in results/summary.json are not modified; the script
writes results/tables/verification.json with the comparison instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

import config  # noqa: E402
from fetch_data import get_data  # noqa: E402
from preprocess import clean, clearness, calibrate  # noqa: E402
from forward_sde import ForwardSDE  # noqa: E402
from rbsde_lsmc import RBSDESSolver  # noqa: E402


def ensure_tables_dir() -> str:
    out = os.path.join("results", "tables")
    os.makedirs(out, exist_ok=True)
    return out


def flatten(d: dict, prefix: str = "") -> list[tuple[str, object]]:
    rows = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            rows += flatten(v, key + ".")
        elif isinstance(v, (list, tuple)):
            rows.append((key, json.dumps(v)))
        else:
            rows.append((key, v))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0,
                    help="limit the number of simulated days (0 = full year)")
    args = ap.parse_args()

    outdir = ensure_tables_dir()
    config.DATA["source"] = "csv"
    site = config.SITES[config.MAIN_SITE_INDEX]
    t0 = time.time()

    raw = get_data(site, config.DATA)
    df = clean(raw, site["tz"])
    df = clearness(df, site, config.CLEAR_SKY)
    calib = calibrate(df, config.DATA["resolution_h"], config)
    print(f"[calib] {site['name']} done in {time.time() - t0:.1f} s", flush=True)

    fwd = ForwardSDE(calib, site, config.SIM, config.CLEAR_SKY)
    solver = RBSDESSolver(config.SYSTEM, config.LSMC)
    year = config.SIM["sim_years"][0]
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="1D")
    if args.days:
        days = days[: args.days]

    sims = []
    t1 = time.time()
    for i, d in enumerate(days):
        sims.append(fwd.simulate_day(d))
        if (i + 1) % 30 == 0:
            print(f"[sim] {i + 1}/{len(days)} days "
                  f"({time.time() - t1:.0f} s)", flush=True)
    print(f"[sim] forward paths done in {time.time() - t1:.1f} s", flush=True)

    t2 = time.time()
    agg = solver.solve_days(sims, config.SYSTEM["ISR"],
                            calib["irradiance"]["lam"],
                            calib["irradiance"]["J"])
    print(f"[solve] {len(sims)} daily RBSDEs done in {time.time() - t2:.1f} s",
          flush=True)

    M = int(config.SIM["M_paths"])
    if args.days:
        M = min(M, len(agg["E_all"]) // len(days))
    n = len(days)
    E_mat = np.asarray(agg["E_all"]).reshape(n, -1)
    K_mat = np.asarray(agg["K_all"]).reshape(n, -1)

    day_index = pd.DatetimeIndex(days).tz_localize(site["tz"])

    # ---- Fig. 1: daily expected energy ---------------------------------
    pd.DataFrame({"date": day_index.strftime("%Y-%m-%d"),
                  "Y0_kWh": agg["Y0_days"]}).to_csv(
        os.path.join(outdir, "fig1_daily_energy.csv"), index=False)

    # ---- Fig. 2: clipped energy ----------------------------------------
    var95 = np.percentile(K_mat, 95)
    rows = []
    for i, d in enumerate(day_index):
        kd = K_mat[i]
        v = float(np.percentile(kd, 95))
        tail = kd[kd >= v]
        rows.append(dict(date=d.strftime("%Y-%m-%d"),
                         mean_kWh=float(kd.mean()),
                         p95_kWh=v,
                         cvar95_kWh=float(tail.mean()) if tail.size else 0.0))
    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "fig2_clipping_daily.csv"), index=False)
    np.savez_compressed(os.path.join(outdir, "simulation_samples.npz"),
                        K_paths=K_mat.astype(np.float32),
                        E_paths=E_mat.astype(np.float32))
    print(f"[fig2] V95 = {var95:.4f} kWh, global mean = {K_mat.mean():.4f}",
          flush=True)

    # ---- Fig. 3: uncertainty shares ------------------------------------
    s = agg["shares"]
    pd.DataFrame({"component": ["irradiance", "temperature", "wind",
                                "cloud_jump"],
                  "share": [s["G"], s["T"], s["v"], s["jump"]]}).to_csv(
        os.path.join(outdir, "fig3_shares.csv"), index=False)

    # ---- Fig. 4: benchmark vs deterministic ----------------------------
    ph = solver.physics
    det_df = df[["GHI", "T2M", "WS2M"]].copy()
    det_daily = det_df.resample("1D").apply(
        lambda x: ph.deliverable_energy(
            x["GHI"].to_numpy().reshape(1, -1),
            x["T2M"].to_numpy().reshape(1, -1),
            x["WS2M"].to_numpy().reshape(1, -1),
            config.DATA["resolution_h"] / 24.0,
            config.SYSTEM["ISR"])[0] if len(x) else np.nan)
    det_daily = det_daily.reindex(day_index)
    det = det_daily.to_numpy()
    y = agg["Y0_days"]
    lo = np.percentile(E_mat, 2.5, axis=1)
    hi = np.percentile(E_mat, 97.5, axis=1)
    pd.DataFrame({"date": day_index.strftime("%Y-%m-%d"),
                  "deterministic_kWh": det,
                  "rbsde_kWh": y,
                  "lo95_kWh": lo,
                  "hi95_kWh": hi}).to_csv(
        os.path.join(outdir, "fig4_benchmark_daily.csv"), index=False)

    from scipy.stats import norm

    def crps_day(ens_day: np.ndarray, truth: float) -> float:
        sd = ens_day.std()
        mu = ens_day.mean()
        z = (truth - mu) / sd
        return sd * (ens_day.size / (ens_day.size + 1)) * (
            z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

    ok = np.isfinite(det)
    rmse = float(np.sqrt(np.mean((det[ok] - y[ok]) ** 2)))
    crps = float(np.mean([crps_day(E_mat[i], det[i]) for i in range(n)
                          if ok[i]]))
    coverage = float(np.mean((det[ok] >= lo[ok]) & (det[ok] <= hi[ok])))
    print(f"[fig4] RMSE={rmse:.4f} CRPS={crps:.4f} coverage={coverage:.3f}",
          flush=True)

    # ---- Fig. 5 and Fig. 6 come from the archived summary ---------------
    with open(os.path.join("results", "summary.json"), encoding="utf-8") as f:
        ref = json.load(f)
    r5 = ref["main_site"]["result5"]
    pd.DataFrame({"isr": r5["isr"], "energy_kWh": r5["energy"],
                  "clipping_kWh": r5["clipping"],
                  "lcoe_usd_per_kWh": r5["lcoe"]}).to_csv(
        os.path.join(outdir, "fig5_isr_sweep.csv"), index=False)
    multi = ref["multisite"]
    pd.DataFrame([dict(site=k, e_mean_kWh=v["E_mean"],
                       share_G=v["shares"]["G"], share_T=v["shares"]["T"],
                       share_v=v["shares"]["v"], share_jump=v["shares"]["jump"])
                  for k, v in multi.items()]).to_csv(
        os.path.join(outdir, "fig6_multisite.csv"), index=False)

    # ---- verification against the archived summary ---------------------
    ver = dict(
        days=int(n),
        reference=dict(mean=ref["main_site"]["result1"]["mean"],
                       median=ref["main_site"]["result1"]["median"],
                       q025=ref["main_site"]["result1"]["q025"],
                       q975=ref["main_site"]["result1"]["q975"],
                       k_mean=ref["main_site"]["result2"][0]["kWh"],
                       cvar95=ref["main_site"]["result2"][3]["kWh"],
                       shares=ref["main_site"]["result3"]),
        rerun=dict(mean=float(np.mean(y)), median=float(np.median(y)),
                   q025=float(np.percentile(y, 2.5)),
                   q975=float(np.percentile(y, 97.5)),
                   k_mean=float(K_mat.mean()), cvar95=float(
                       np.mean(K_mat[K_mat >= np.percentile(K_mat, 95)])),
                   shares={k: float(v) for k, v in s.items()}),
        benchmark=dict(rmse=rmse, crps=crps, coverage=coverage))
    with open(os.path.join(outdir, "verification.json"), "w",
              encoding="utf-8") as f:
        json.dump(ver, f, indent=2)
    print("[verify]", json.dumps(ver, indent=2)[:600], flush=True)

    # ---- SQLite database ------------------------------------------------
    db = os.path.join("results", "rbsde.sqlite")
    if os.path.exists(db):
        os.remove(db)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE model_config (key TEXT, value TEXT)")
    con.executemany("INSERT INTO model_config VALUES (?,?)",
                    [(k, json.dumps(v)) for k, v in
                     dict(data=config.DATA, system=config.SYSTEM,
                          sim=config.SIM, lsmc=config.LSMC,
                          econ=config.ECON).items()])
    con.execute("CREATE TABLE sites (name TEXT, label TEXT, lat REAL, "
                "lon REAL, elev_m REAL, timezone TEXT)")
    con.executemany("INSERT INTO sites VALUES (?,?,?,?,?,?)",
                    [(s["name"], s["label"], s["lat"], s["lon"],
                      s["elev"], s["tz"]) for s in config.SITES])
    con.execute("CREATE TABLE params (site TEXT, key TEXT, value TEXT)")
    for f in sorted(os.listdir("results")):
        if f.startswith("params_") and f.endswith(".json"):
            site_name = f[len("params_"):-len(".json")]
            with open(os.path.join("results", f), encoding="utf-8") as fh:
                p = json.load(fh)
            con.executemany("INSERT INTO params VALUES (?,?,?)",
                            [(site_name, k, json.dumps(v))
                             for k, v in flatten(p)])
    con.execute("CREATE TABLE daily_energy (site TEXT, date TEXT, "
                "Y0_kWh REAL)")
    con.executemany("INSERT INTO daily_energy VALUES (?,?,?)",
                    [(site["name"], d.strftime("%Y-%m-%d"), float(v))
                     for d, v in zip(day_index, y)])
    con.execute("CREATE TABLE clipping_daily (site TEXT, date TEXT, "
                "mean_kWh REAL, p95_kWh REAL, cvar95_kWh REAL)")
    con.executemany("INSERT INTO clipping_daily VALUES (?,?,?,?,?)",
                    [(site["name"], r["date"], r["mean_kWh"], r["p95_kWh"],
                      r["cvar95_kWh"]) for r in rows])
    con.execute("CREATE TABLE benchmark_daily (site TEXT, date TEXT, "
                "deterministic_kWh REAL, rbsde_kWh REAL, lo95_kWh REAL, "
                "hi95_kWh REAL)")
    con.executemany("INSERT INTO benchmark_daily VALUES (?,?,?,?,?,?)",
                    [(site["name"], d.strftime("%Y-%m-%d"),
                      None if not np.isfinite(dd) else float(dd),
                      float(yy), float(l), float(h))
                     for d, dd, yy, l, h in zip(day_index, det, y, lo, hi)])
    con.execute("CREATE TABLE shares (site TEXT, component TEXT, "
                "share REAL)")
    con.executemany("INSERT INTO shares VALUES (?,?,?)",
                    [(site["name"], c, float(v)) for c, v in
                     [("irradiance", s["G"]), ("temperature", s["T"]),
                      ("wind", s["v"]), ("cloud_jump", s["jump"])]])
    con.execute("CREATE TABLE isr_sweep (site TEXT, isr REAL, "
                "energy_kWh REAL, clipping_kWh REAL, lcoe_usd_per_kWh REAL)")
    con.executemany("INSERT INTO isr_sweep VALUES (?,?,?,?,?)",
                    [(site["name"], a, b, c, d) for a, b, c, d in
                     zip(r5["isr"], r5["energy"], r5["clipping"], r5["lcoe"])])
    con.execute("CREATE TABLE multisite (site TEXT, e_mean_kWh REAL, "
                "share_G REAL, share_T REAL, share_v REAL, share_jump REAL)")
    con.executemany("INSERT INTO multisite VALUES (?,?,?,?,?,?)",
                    [(k, v["E_mean"], v["shares"]["G"], v["shares"]["T"],
                      v["shares"]["v"], v["shares"]["jump"])
                     for k, v in multi.items()])
    con.commit()
    con.close()
    print(f"[db] wrote {db}", flush=True)
    print(f"[done] total {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
