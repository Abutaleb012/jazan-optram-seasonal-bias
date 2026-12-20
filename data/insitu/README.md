# Ground soil moisture, Walnut Gulch test area

`walnut_gulch_insitu_daily_2019_2026.csv`: daily values, 2019-01-01 to 2026-12-19, retrieved 2026-12-20.

| Column | Source |
| --- | --- |
| scan2026_sm5_pct, scan2026_sm10_pct | NRCS SCAN station 2026 "Walnut Gulch #1" (31.74368 N, 110.05185 W), volumetric soil moisture at 2 in (5 cm) and 4 in (10 cm), percent; NRCS AWDB REST API, element SMS, daily |
| scan2026_prcp_mm | same station, daily precipitation (inches converted to mm) |
| crn53132_sm5_pct | NOAA USCRN 53132 "Elgin 5 S" (31.59 N, 110.50 W), SOIL_MOISTURE_5_DAILY (m3/m3, converted to percent); NCEI daily01 files |
| crn53132_prcp_mm | same station, P_DAILY_CALC (mm) |

Missing values are blank (USCRN -99 removed).
