# -*- coding: utf-8 -*-
"""Download all four sites from NASA POWER with pacing between requests,
then cache each as data/<site>.csv for offline reuse."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from fetch_data import fetch_nasa_power

os.makedirs(config.DATA["csv_dir"], exist_ok=True)
ok = []
for i, site in enumerate(config.SITES):
    path = os.path.join(config.DATA["csv_dir"], site["name"] + ".csv")
    if os.path.exists(path):
        print(f"[skip] {site['name']} already cached")
        ok.append(site["name"])
        continue
    print(f"[{i + 1}/{len(config.SITES)}] downloading {site['name']} ...")
    df = fetch_nasa_power(site, config.DATA["start_year"], config.DATA["end_year"])
    df.reset_index().to_csv(path, index=False)
    print(f"  -> {path}  ({len(df)} rows)")
    ok.append(site["name"])
    if i < len(config.SITES) - 1:
        time.sleep(45)  # pace to avoid NASA POWER rate limiting

print("DONE:", ok)
