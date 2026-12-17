# -*- coding: utf-8 -*-
"""Debug: inspect one day's Z-decomposition in the RBSDE solver."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from fetch_data import get_data
from preprocess import clean, clearness, calibrate
from forward_sde import ForwardSDE
from rbsde_lsmc import RBSDESSolver

site = config.SITES[config.MAIN_SITE_INDEX]
raw = get_data(site, config.DATA)
df = clean(raw, site["tz"])
df = clearness(df, site, config.CLEAR_SKY)
calib = calibrate(df, config.DATA["resolution_h"], config)

sim_cfg = dict(config.SIM); sim_cfg["M_paths"] = 500
fwd = ForwardSDE(calib, site, sim_cfg, config.CLEAR_SKY)
sim = fwd.simulate_day(pd.Timestamp("2020-06-15", tz=site["tz"]))

solver = RBSDESSolver(config.SYSTEM, config.LSMC)
res = solver.solve_day(sim, config.SYSTEM["ISR"], calib["irradiance"]["lam"],
                       calib["irradiance"]["J"])

print("Y0 =", res["Y0"], " E_path mean =", res["E_path"].mean(),
      " K_path mean =", res["K_path"].mean())
print("ZG2 sum*dt =", res["ZG2"].sum() * (sim["times"][1] - sim["times"][0]).total_seconds() / 86400.0)
print("ZT2 sum*dt =", res["ZT2"].sum() * (sim["times"][1] - sim["times"][0]).total_seconds() / 86400.0)
print("Zv2 sum*dt =", res["Zv2"].sum() * (sim["times"][1] - sim["times"][0]).total_seconds() / 86400.0)
print("shares =", res["shares"])
print("k range:", sim["k"].min(), sim["k"].max())
print("T range:", sim["T"].min(), sim["T"].max())
print("v range:", sim["v"].min(), sim["v"].max())
print("G range:", sim["G"].min(), sim["G"].max())
print("dW G std per step:", np.std(sim["dW"][:, :, 0]))
print("dW T std per step:", np.std(sim["dW"][:, :, 1]))
print("dW v std per step:", np.std(sim["dW"][:, :, 2]))
