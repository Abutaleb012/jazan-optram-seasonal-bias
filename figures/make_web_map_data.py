"""Build the data files for the interactive web map in docs/.

Each 250 m product is reprojected (nearest neighbour) from EPSG:32638 to a
Web Mercator (EPSG:3857) grid and stored losslessly as a PNG in which the red
and green channels hold a 16-bit code: code 0 is nodata, and
value = lo + (code - 1) * step. Values are rounded to half of the last
decimal shown in the popup (for example 0.0005 for three decimals), which keeps
the PNGs small. The page decodes these PNGs in the
browser, colors them, and reads exact cell values on click.

Run from the repository root:
    python3 figures/make_web_map_data.py
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
PROD = ROOT / "data" / "products"
STAT = ROOT / "data" / "static"
DST_CRS = "EPSG:3857"

# id, file, band, group, title, units, description, colormap, display range, decimals, kind
LAYERS = [
    ("optram_mean", PROD / "optram_mean.tif", 1, "Wetness", "Mean OPTRAM wetness", "relative (0 to 1)",
     "Mean of all valid months, January 2019 to November 2026, with the pooled trapezoid. 0 = dry edge, 1 = wet edge; relative wetness, not volumetric soil moisture.",
     "YlGnBu", (0, 0.8), 3, "continuous"),
    ("climatology", PROD / "climatology_12months.tif", None, "Wetness", "Monthly climatology", "relative (0 to 1)",
     "Mean OPTRAM wetness for each calendar month (pooled trapezoid). Use the month slider. Compare December and January with May and June to see the winter excess.",
     "YlGnBu", (0, 1), 3, "continuous"),
    ("seasonal_amplitude", PROD / "seasonal_amplitude.tif", 1, "Wetness", "Seasonal amplitude", "relative",
     "Range of the monthly climatology (wettest month minus driest month).",
     "magma_r", (0, 0.5), 3, "continuous"),
    ("peak_month", PROD / "peak_month.tif", 1, "Wetness", "Peak month", "month",
     "Calendar month with the highest climatological wetness. August peaks follow the summer monsoon rains; December and January peaks over vegetation are largely the seasonal bias.",
     "months", (1, 12), 0, "month"),
    ("dry_season_baseline", PROD / "dry_season_baseline.tif", 1, "Wetness", "Dry-season baseline", "relative (0 to 1)",
     "Median wetness over the four driest calendar months of each cell.",
     "YlGnBu", (0, 0.8), 3, "continuous"),
    ("winter_excess_pooled", PROD / "winter_excess_vs_mayjun.tif", 1, "Seasonal bias", "Winter excess, pooled trapezoid", "relative wetness",
     "December to January mean minus May to June mean with one pooled trapezoid. Positive values over vegetation are the seasonal bias described in the paper (Section 4.4).",
     "RdBu", (-0.3, 0.3), 3, "continuous"),
    ("winter_excess_seasonal", PROD / "winter_excess_season_edges.tif", 1, "Seasonal bias", "Winter excess, season-specific edges", "relative wetness",
     "The same difference after fitting separate winter (November to February) and non-winter trapezoids. Low-slope cells only.",
     "RdBu", (-0.3, 0.3), 3, "continuous"),
    ("ndvi_mean", PROD / "ndvi_record_mean.tif", 1, "Seasonal bias", "Mean NDVI", "NDVI",
     "Record-mean Sentinel-2 NDVI. The winter excess grows with NDVI.",
     "YlGn", (0, 0.5), 3, "continuous"),
    ("wet_months", PROD / "wet_months_per_year.tif", 1, "Robust products", "Wet months per year", "months",
     "Average number of months per year with OPTRAM wetness of 0.5 or more.",
     "YlGnBu", (0, 12), 1, "continuous"),
    ("wetgreen_months", PROD / "wetgreen_months_per_year.tif", 1, "Robust products", "Wet-green months per year", "months",
     "Average number of months per year that are both wet (OPTRAM of 0.5 or more) and green (NDVI of 0.25 or more).",
     "YlGn", (0, 6), 1, "continuous"),
    ("trend", PROD / "trend_sen_per_year.tif", 1, "Trend and validation", "Wetness trend (Sen slope)", "per year",
     "Sen slope of monthly anomalies, 2019 to 2026. Tick the box to show only cells significant after false-discovery-rate control.",
     "RdBu", (-0.03, 0.03), 4, "continuous"),
    ("rain_r", PROD / "rain_corr_best_r.tif", 1, "Trend and validation", "Correlation with rainfall", "r",
     "Best correlation between OPTRAM and CHIRPS rainfall anomalies at a lag of 0 to 2 months.",
     "RdBu", (-0.6, 0.6), 2, "continuous"),
    ("smap_r", PROD / "smap_block_corr_anom.tif", 1, "Trend and validation", "Correlation with SMAP L4", "r",
     "Correlation of OPTRAM and SMAP L4 surface soil moisture anomalies over 11 km blocks.",
     "viridis", (0, 0.6), 2, "continuous"),
    ("elevation", STAT / "elevation.tif", 1, "Terrain", "Elevation", "m",
     "Copernicus DEM elevation on the 250 m grid.", "terrain", (0, 2000), 0, "continuous"),
    ("slope", STAT / "slope.tif", 1, "Terrain", "Slope", "degrees",
     "Slope from the DEM. The paper's statistics use low-slope cells (8 degrees or less).", "cividis", (0, 30), 1, "continuous"),
]
HIDDEN = [  # decoded for popups and masks, not offered as map layers
    ("trend_sig", PROD / "trend_fdr_significant.tif", 1, "flag"),
    ("rain_lag", PROD / "rain_corr_best_lag.tif", 1, "int"),
    ("n_valid", PROD / "n_valid_months.tif", 1, "int"),
]


def lut(name, n=256):
    cm = colormaps[name].resampled(n)
    return [[int(round(c * 255)) for c in cm(i)[:3]] for i in range(n)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(PROD / "optram_mean.tif") as src:
        src_crs, src_tf, W, H, src_bounds = src.crs, src.transform, src.width, src.height, src.bounds
    dst_tf, dW, dH = calculate_default_transform(src_crs, DST_CRS, W, H, *src_bounds)
    merc = (dst_tf.c, dst_tf.f + dst_tf.e * dH, dst_tf.c + dst_tf.a * dW, dst_tf.f)
    ll = transform_bounds(DST_CRS, "EPSG:4326", *merc)

    def warp(path, band):
        with rasterio.open(path) as s:
            a = s.read(band).astype("float32")
            nd = s.nodata
        a[(a == nd) | ~np.isfinite(a)] = np.nan
        d = np.full((dH, dW), np.nan, "float32")
        reproject(a, d, src_transform=src_tf, src_crs=src_crs, dst_transform=dst_tf, dst_crs=DST_CRS,
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        return d

    def encode(arr, fname, decimals=0):
        v = arr[np.isfinite(arr)]
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
        step = 0.5 * 10.0 ** (-decimals)
        if (hi - lo) / step > 65534:
            step = (hi - lo) / 65534
        code = np.zeros(arr.shape, "uint32")
        ok = np.isfinite(arr)
        code[ok] = np.round((arr[ok] - lo) / step).astype("uint32") + 1
        rgba = np.zeros(arr.shape + (4,), "uint8")
        rgba[..., 0] = code >> 8
        rgba[..., 1] = code & 255
        rgba[..., 3] = 255
        Image.fromarray(rgba, "RGBA").save(OUT / fname, optimize=True)
        return {"file": fname, "lo": lo, "step": step}

    meta = {"width": dW, "height": dH, "merc_bounds": merc,
            "latlng_bounds": [[ll[1], ll[0]], [ll[3], ll[2]]],
            "pixel_m": dst_tf.a, "layers": [], "hidden": {}, "colormaps": {}}
    cmaps = set()
    for lid, path, band, group, title, units, desc, cmap, rng, dec, kind in LAYERS:
        if lid == "climatology":
            files = []
            for m in range(1, 13):
                files.append(encode(warp(path, m), f"{lid}_{m:02d}.png", dec))
            enc = {"bands": files}
        else:
            enc = encode(warp(path, band), f"{lid}.png", dec)
        if kind == "continuous":
            cmaps.add(cmap)
        meta["layers"].append({"id": lid, "group": group, "title": title, "units": units, "desc": desc,
                               "cmap": cmap, "range": list(rng), "decimals": dec, "kind": kind, **enc})
        print("wrote", lid)
    for lid, path, band, kind in HIDDEN:
        meta["hidden"][lid] = {**encode(warp(path, band), f"{lid}.png"), "kind": kind}
    for c in sorted(cmaps):
        meta["colormaps"][c] = lut(c)
    # regional monthly series for the season ribbon (native grid, low-slope cells)
    with rasterio.open(STAT / "slope.tif") as s_, rasterio.open(PROD / "ndvi_record_mean.tif") as n_, \
            rasterio.open(PROD / "climatology_12months.tif") as c_:
        slope_, ndvi_, clim_ = s_.read(1), n_.read(1), c_.read().astype("float64")
        clim_[clim_ == c_.nodata] = np.nan
    low = (slope_ >= 0) & (slope_ <= 8)
    veg = low & (ndvi_ >= 0.30) & (ndvi_ != -9999)
    meta["series"] = {
        "all_low_slope": [round(float(np.nanmedian(b[low])), 4) for b in clim_],
        "ndvi_ge_030": [round(float(np.nanmedian(b[veg])), 4) for b in clim_],
        "n_all": int(np.isfinite(clim_[0][low]).sum()), "n_veg": int(np.isfinite(clim_[0][veg]).sum()),
    }
    with open(ROOT / "params" / "jazan_aoi.geojson") as f:
        meta["aoi"] = json.load(f)
    with open(ROOT / "params" / "jazan_scene_points.geojson") as f:
        pts = json.load(f)
    meta["points"] = [[round(p["geometry"]["coordinates"][1], 5), round(p["geometry"]["coordinates"][0], 5),
                       p["properties"]["stratum"]] for p in pts["features"]]
    # final wording, grouping and order of the layer panel (edited by hand, kept in params/)
    with open(ROOT / "params" / "web_map_jazan_layer_text.json") as f:
        txt = json.load(f)
    for lay in meta["layers"]:
        lay.update(txt["layers"].get(lay["id"], {}))
    rank = {k: i for i, k in enumerate(txt["order"])}
    meta["layers"].sort(key=lambda l: rank.get(l["id"], 999))
    with open(OUT / "meta.json", "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("grid", dW, "x", dH, "pixel", round(dst_tf.a, 1), "m (Web Mercator)")


if __name__ == "__main__":
    main()
