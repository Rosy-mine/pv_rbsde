# data/

Hourly meteorological series for the four study sites, downloaded from the
NASA POWER hourly API (community `RE`) for 2014-01-01 through 2023-12-31.

| File | Site | Latitude | Longitude | Elevation |
|---|---|---|---|---|
| `Tibet_Lhasa.csv` | Tibet (Lhasa) | 29.65 N | 91.10 E | 3650 m |
| `Jiangsu_Nantong.csv` | Jiangsu (Nantong) | 31.98 N | 120.89 E | 6 m |
| `Sichuan_Chengdu.csv` | Sichuan (Chengdu) | 30.66 N | 104.06 E | 500 m |
| `Gansu_Dunhuang.csv` | Gansu (Dunhuang) | 40.14 N | 94.66 E | 1139 m |

## Columns

| Column | Unit | NASA POWER parameter | Description |
|---|---|---|---|
| `datetime` | UTC+8 | -- | hourly timestamp, `YYYY-MM-DD HH:MM:SS+08:00` |
| `GHI` | W m-2 | `ALLSKY_SFC_SW_DWN` | global horizontal irradiance |
| `T2M` | degC | `T2M` | air temperature at 2 m |
| `WS2M` | m s-1 | `WS2M` | wind speed at 2 m |

## Notes

* 87,648 rows per file (3652 days x 24 h), no missing values.
* The API returns UTC; the files were shifted to UTC+8. The first record is
  2014-01-01 08:00 and the last is 2024-01-01 07:00, so the first and last
  local days are partial and are dropped by the daily aggregation.
* Exact request URLs: `nasa_power_queries.json`.
* Source and acknowledgement: NASA POWER, https://power.larc.nasa.gov.
  NASA data are in the public domain; please acknowledge NASA POWER when
  reusing these files.
