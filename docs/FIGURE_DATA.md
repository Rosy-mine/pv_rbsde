# Figure and table to data mapping

All paths are relative to the repository root. Every array plotted in the
manuscript is available as a tidy CSV or NPZ file; `results/rbsde.sqlite`
contains the same content as relational tables.

| Paper element | Data file | Columns / shape |
|---|---|---|
| Figure 1, daily expected energy | `results/tables/fig1_daily_energy.csv` | `date, Y0_kWh` (365) |
| Figure 1, image | `results/figures/fig1_daily_energy.png`, `results/figures_new/fig1_daily_energy_line.png` | manuscript uses the line variant |
| Figure 2, clipping loss | `results/tables/fig2_clipping_daily.csv` | `date, mean_kWh, p95_kWh, cvar95_kWh` |
| Figure 2, full distribution | `results/tables/simulation_samples.npz` -> `K_paths` | (365, 3000) float32, kWh |
| Figure 2, image | `results/figures/fig2_clipping_loss.png` | |
| Figure 3, uncertainty shares | `results/tables/fig3_shares.csv` | `component, share` |
| Figure 3, image | `results/figures/fig3_uncertainty_decomposition.png` | stacked bar |
| Figure 4, benchmark | `results/tables/fig4_benchmark_daily.csv` | `date, deterministic_kWh, rbsde_kWh, lo95_kWh, hi95_kWh` |
| Figure 4, path ensemble | `results/tables/simulation_samples.npz` -> `E_paths` | (365, 3000) float32, kWh |
| Figure 4, image | `results/figures/fig4_benchmark.png` | |
| Figure 5, ISR sweep | `results/tables/fig5_isr_sweep.csv` | `isr, energy_kWh, clipping_kWh, lcoe_usd_per_kWh` |
| Figure 5, image | `results/figures/fig5_isr_sensitivity.png` | |
| Figure 6, multi-site | `results/tables/fig6_multisite.csv` | `site, e_mean_kWh, share_G, share_T, share_v, share_jump` |
| Figure 6, image | `results/figures/fig6_multisite.png`, `results/figures_new/fig6_multisite_pie.png` | |
| Table 3, calibrated parameters | `results/params_<site>.json` | one JSON per site |
| Table 5, clipping statistics | `results/figures/table_clipping.csv` | `metric, kWh` |
| Table 6, benchmark metrics | `results/figures/table_benchmark.csv` | `rmse, crps, coverage` |
| Numbers quoted in the text | `results/summary.json` | means, shares, RMSE, coverage |
| Reproducibility check | `results/tables/verification.json` | rerun vs archived summary |

## Notes

* `results/tables/verification.json` documents that a fresh run of
  `code/export_figure_data.py` reproduces `results/summary.json` to machine
  precision (mean daily energy 0.8354398199898486 vs 0.8354398199898444 kWh).
* `results/figures/` holds the base outputs of `code/analysis.py`;
  `results/figures_new/` holds the layout variants used in the manuscript.
* The SQLite database uses the same column names as the CSVs, with an extra
  `site` column where a table covers more than one site.
