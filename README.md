# Pooled OPTRAM edges are not seasonally stable in two drylands: Jazan, Saudi Arabia, and Walnut Gulch, Arizona

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25735716.svg)](https://doi.org/10.5281/zenodo.25735716)


Code, parameters and derived products for the paper:

> Abutaleb, A. (2026). *Pooled OPTRAM edges are not seasonally stable in two drylands: Sentinel-2 evidence from Jazan, Saudi Arabia, and Walnut Gulch, Arizona.* Manuscript under review.

The study builds a monthly 250 m OPTRAM relative-wetness record for 12,959 km² of Jazan Province (January 2019 to November 2026) from Sentinel-2. With one pooled trapezoid, vegetated pixels show a December to January wetness excess. Sentinel-1, SMAP L4 and ERA5-Land show that this excess is not soil water. It comes from a winter darkening of Sentinel-2 B12 that is largest over vegetation and on sun-facing slopes, and the non-linear STR transform amplifies it.

OPTRAM values here are **relative, uncalibrated wetness (0 = dry edge, 1 = wet edge)**, not volumetric soil moisture.

## Interactive map

Explore the 250 m products in the browser: **https://abutaleb012.github.io/jazan-optram-seasonal-bias/**

A seven-step guided tour walks through the paper's argument: the seasonal cycle, where the winter excess sits, why it is not soil water, the season-specific correction, and the results that hold up. The full layer list covers the wetness, seasonal-bias, robust, validation and terrain products, with a playable month ribbon for the climatology and a swipe comparison of the winter excess with pooled and season-specific trapezoids. Clicking a cell shows all of its values and its 12-month wetness cycle. The page lives in `docs/`; `figures/make_web_map_data.py` rebuilds its data files from `data/products/`.

## Repository layout

| Folder | Contents |
| --- | --- |
| `scripts/` | Earth Engine export scripts and local analysis scripts, numbered in run order |
| `params/` | Study-area boundary, trapezoid edges (pooled and seasonal), the 20 m edge samples, and the 720 control points |
| `data/static/` | Elevation, slope and WorldCover cropland fraction on the 250 m grid |
| `data/products/` | Derived 250 m products (seasonal cycle, peak month, wet months, trends, winter excess, winter caution flag) |
| `results/` | Numerical results behind the tables (JSON and CSV), including `results/mechanism/` for Section 4.6 |
| `provenance/` | Earth Engine provenance records: collections, filters, parameters, task IDs and run times |
| `figures/` | Scripts that draw the paper figures and build the web map data |
| `docs/` | The interactive map (GitHub Pages) |

All rasters use the same grid: WGS 84 / UTM zone 38N (EPSG:32638), 250 m cells, 804 by 748, transform `[250, 0, 122250, 0, -250, 1999000]`, nodata −9999.

## Scripts

| Script | Runs in | Purpose |
| --- | --- | --- |
| `01_gee_monthly_optram.py` | Earth Engine | Probe; draw 20 m edge samples; export monthly OPTRAM, NDVI, valid fraction, CHIRPS v3 and SMAP L4 |
| `02_fit_optram_edges.py` | Local | Fit the pooled dry and wet edges (5th and 95th STR percentiles in 0.02 NDVI bins) |
| `03_analyze_wetness_dynamics.py` | Local | Climatology, peak month, wet and wet-green months, retention, Sen slope with an autocorrelation-corrected Mann-Kendall test, rainfall and SMAP correlation |
| `05_gee_s1_climatology.py` | Earth Engine | Sentinel-1 ascending VV and VH monthly climatology (one export per calendar month) |
| `07_gee_revision_runs.py` | Earth Engine | Season-specific and non-winter-edge OPTRAM at 20 m, monthly STR, clear-scene counts, per-scene values at the 720 control points, ERA5-Land |
| `08_revision_analyses.py` | Local | Seasonal edges, winter-excess diagnostics, correction variants, bootstrap intervals, false-discovery control, Pettitt test |
| `09_dry_edge_anchor.py` | Local | Month-specific dry-edge variant (approximate, 250 m) |
| `10_mechanism_checks.py` | Local | Sentinel-1, ERA5-Land and per-scene checks of the winter excess; exact correction variants; STR and NDVI split |
| `11_gee_lst_dew.py` | Earth Engine | Landsat 8/9 and MODIS surface temperature minus ERA5-Land air temperature at overpass, with downward solar radiation; ERA5-Land dew frequency |
| `12_lst_dew_analysis.py` | Local | Thermal check of the winter excess: the pre-specified energy-scaled thermal trapezoid (inconclusive, reported in Supplementary Section S1) and the bare-referenced cooling index used in the paper; ERA5-Land dew frequency. Results in `results/thermal_dew/` |
| `13_mechanism_tests.py` | Local | Second review round: BRDF prediction (HLS v2.0 coefficients), spectral shape of the winter change, equal-sun months, sun-angle normalization of every scene, B12/NDVI decomposition, view-angle regression, at the 720 fixed points |
| `14_uncertainty_and_edges.py` | Local | Year-bootstrap intervals for edges and the monthly dry edge; winter excess winter by winter; intervals for the winter/August ratios; paired bootstrap of SMAP correlation differences; quadratic, non-parametric and stratum-specific edges; composition check |
| `15_gee_second_round.py` | Earth Engine | Sun-normalized monthly OPTRAM, the month-specific dry edge at 20 m, and Level-1C against Level-2A B12 |
| `16_extra_checks.py` | Local | Tilt per winter, standardized seasonal changes, rain response, trends by cover with and without Dec-Feb, unclipped STR/NDVI split. Results of 13, 14 and 16 in `results/second_round/` |
| `17_round3_checks.py` | Local | Third review round: season-specific edges within strata, results by year at the fixed points, equal-sun pairs by year, B12 propagation through Eq. (1), monthly regression with Newey-West errors, drift of the excess, monthly wet edge, cropland effects, SMAP blocks by vegetation, trend intervals, Table 8 intervals. Results in `results/round3/` |
| `scripts/18_round3_exports.py` | Round-3 exports: Level-1C vs Level-2A B12, canopy-water (NDMI) test, local BRDF fit per stratum, Sentinel-1 descending vs ascending → `results/round3/round3_exports.json` |
| `scripts/19_gee_walnut_gulch.py` | Second test area (Walnut Gulch / upper San Pedro, Arizona): edge samples, monthly NDVI/STR stacks, CHIRPS/SMAP, fixed points and the two ground stations (SCAN 2026, USCRN 53132) |
| `scripts/20_walnut_gulch_analysis.py` | Walnut Gulch diagnostics: edge tilt, regional winter/August ratios, ground-truth comparison at SCAN 2026 and USCRN 53132, fixed points |
| `scripts/21_month_specific_dry_edge.py` | Table 10: exact 20 m month-specific dry edge (Earth Engine stage monthdry) against the pooled record |
| `scripts/22_walnut_gulch_valid_trapezoid.py` | Walnut Gulch with valid edges: linear (invalid at low NDVI), exponential, monthly-composite and Jazan edges, validity checks, station skill (r, RMSE, ubRMSE, bias, winter residual, 30-day block bootstrap), leave-one-year-out season-specific edges, equal-sun pairs, local BRDF → `results/walnut_gulch/walnut_gulch_valid_trapezoid.json` |
| `scripts/23_jazan_robustness.py` | Jazan out-of-sample season-specific edges at the fixed points (leave-one-year-out, spatial half split ×50), regional baselines (exponential, class-specific, monthly-composite), sensitivity analyses → `results/round4/jazan_robustness.json`, `tilt_sensitivity.json` |
| `scripts/24_walnut_gulch_exp_monthly.py` | Walnut Gulch monthly station correlations and regional changes with the exponential edges → `results/walnut_gulch/wg_exp_monthly.json` |
| `scripts/27_wg_paired_sensitivity.py` | Walnut Gulch paired comparisons on common dates, sensitivity of the exponential edges, SAVI-linear vs NDVI-exponential edges → `results/walnut_gulch/wg_paired_sensitivity.json` |
| `scripts/26_wg_support_stats.py` | Walnut Gulch support statistics: station NDVI range, edge gaps at station pixel-dates, 30-day blocks, effective sample sizes → `results/walnut_gulch/wg_support_stats.json` |
| `scripts/25_per_scene_edges.py` | Per-scene edge baselines (single-date and ±30-day sliding window) at the fixed points and stations of both sites → `results/round4/per_scene_edges.json`. Inputs: `data/scenes/*.csv.gz` |

Numbers 04 and 06 are not used: 04 was never created, and 06 was an earlier Sentinel-1 comparison replaced by script 10.

## How to reproduce

1. Install Python 3.10 or later and the packages in `requirements.txt`. Register a Google Cloud project for Earth Engine and run `earthengine authenticate`.
2. Run the Earth Engine stages from the repository root, for example:
   ```bash
   python scripts/01_gee_monthly_optram.py probe  --project YOUR_PROJECT --aoi params/jazan_aoi.geojson
   python scripts/01_gee_monthly_optram.py export --project YOUR_PROJECT --aoi params/jazan_aoi.geojson --edges params/optram_edges_pooled.json
   python scripts/05_gee_s1_climatology.py export --project YOUR_PROJECT --aoi params/jazan_aoi.geojson
   python scripts/07_gee_revision_runs.py seasonal --project YOUR_PROJECT --aoi params/jazan_aoi.geojson --edges params/optram_edges_seasonal.json
   python scripts/07_gee_revision_runs.py scenes   --project YOUR_PROJECT --aoi params/jazan_aoi.geojson --points params/jazan_scene_points.geojson
   python scripts/07_gee_revision_runs.py era5     --project YOUR_PROJECT --aoi params/jazan_aoi.geojson
   ```
   Exports go to the Google Drive folder `jazan_optram_gee`. Download them into one local folder, for example `exports/`. The exports used in the paper are archived on Zenodo (see Data availability).
3. Run the local analyses:
   ```bash
   python scripts/02_fit_optram_edges.py params/jazan_optram_edge_samples_201901_202611.csv --out-dir params
   python scripts/03_analyze_wetness_dynamics.py --in exports --out out/dynamics --mask data/static/elevation.tif --slope data/static/slope.tif --max-slope 8
   python scripts/08_revision_analyses.py --gee exports --src data/static --samples params/jazan_optram_edge_samples_201901_202611.csv --out out/revision
   python scripts/09_dry_edge_anchor.py exports data/static out/revision
   python scripts/10_mechanism_checks.py --gee exports --new exports --src data/static --out out/revision/mech
   ```
   In the paper, the original exports and the revision exports were kept in separate folders, which is why script 10 takes `--gee` and `--new`. Both can point to the same folder.
4. Draw the figures with the scripts in `figures/`; each states its arguments in its first lines.

Earth Engine collections change over time, so a rerun can differ slightly from the archived exports. The files in `provenance/` record the collections, filters and dates used here.

## Data sources

Sentinel-2 L2A harmonized and Cloud Score+; Sentinel-1 GRD; SMAP L4 v008; CHIRPS v3; ERA5-Land monthly; ESA WorldCover v200; Copernicus DEM GLO-30. All were accessed through Google Earth Engine on 12 to 14 December 2026. Contains modified Copernicus Sentinel data (2019 to 2026).

## Data availability

The monthly 250 m OPTRAM, NDVI, valid-fraction, STR, CHIRPS, SMAP, Sentinel-1 and ERA5-Land exports used in the paper are too large for this repository and are archived on Zenodo: [DOI to be added].

## Citation

If you use this code or these products, please cite the paper and this repository (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). Derived data products in `data/products/` and `results/`: CC BY 4.0.

## Environment

`requirements.txt` lists minimum versions; `requirements-lock.txt` lists the exact versions used for the analyses of the revised manuscript (Python 3.13). Earth Engine scripts need `earthengine-api` and an Earth Engine project of your own.

## Scene extracts

`data/scenes/` holds the clear-sky fixed-point and station extracts used by scripts 22, 23 and 25 (gzip CSV): Jazan, 720 points, 2023 to 2025; Walnut Gulch, 480 points and two station buffers, 2019 to 2026 (rows without B12 removed).
