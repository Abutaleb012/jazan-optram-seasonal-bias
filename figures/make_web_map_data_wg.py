"""Walnut Gulch layers for the interactive web map (docs/data/wg/).

Stage 1 (needs the Earth Engine monthly exports; set WG_GEE to their folder) writes 100 m products to
data/products_wg/: the monthly climatology of W with the valid local exponential edges (script 22), the winter
excess (December-January minus May-June) with pooled and season-specific exponential edges, the August change,
the peak month and record-mean NDVI. Stage 2 encodes them for the web map in the same lossless PNG format as
make_web_map_data.py and adds the two ground stations (monthly climatologies of 5 cm soil moisture, STR and W)
and regional series.
Run from the repository root:  WG_GEE=<folder> python3 figures/make_web_map_data_wg.py
"""
import glob, json, os, re
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "data" / "products_wg"; OUT = ROOT / "docs" / "data" / "wg"
G = os.environ.get("WG_GEE", "")
E = json.load(open(ROOT / "results" / "walnut_gulch" / "walnut_gulch_valid_trapezoid.json"))["E_edges"]
STATIONS = {"scan2026": ("SCAN 2026, Walnut Gulch #1", 31.74368, -110.05185, 589807.9, 3512416.1, "scan2026_sm5_pct"),
            "crn53132": ("USCRN 53132, Elgin 5 S", 31.59, -110.50, 547436.9, 3495100.2, "crn53132_sm5_pct")}
WINTER = [11, 12, 1, 2]

def W(e, n, s):
    d = e["dry"][0] * np.exp(e["dry"][1] * n); w = e["wet"][0] * np.exp(e["wet"][1] * n)
    return np.clip((s - d) / (w - d), 0, 1)

def stage1():
    def rd(p):
        A, nm = [], []
        for f in sorted(glob.glob(f"{G}/wg_{p}_monthly_20??.tif")):
            with rasterio.open(f) as s: x = s.read().astype("float32"); x[x <= -9990] = np.nan; A.append(x); nm += list(s.descriptions); prof = s.profile
        return np.concatenate(A), nm, prof
    N, names, prof = rd("ndvi"); S, _, _ = rd("str"); V, _, _ = rd("validfrac")
    N[V < 0.5] = np.nan; S[V < 0.5] = np.nan
    mon = np.array([int(re.match(r"m\d{4}_(\d{2})", n).group(1)) for n in names])
    Wp = W(E["X"], N, S)
    Ws = np.where(np.isin(mon, WINTER)[:, None, None], W(E["X_winter"], N, S), W(E["X_nonwinter"], N, S))
    clim = np.stack([np.nanmean(Wp[mon == m], 0) for m in range(1, 13)]).astype("float32")
    cs = np.stack([np.nanmean(Ws[mon == m], 0) for m in range(1, 13)])
    mj = np.nanmean(clim[[4, 5]], 0)
    prods = {"climatology_12months": clim,
             "winter_excess_exp": np.nanmean(clim[[11, 0]], 0) - mj,
             "winter_excess_season": np.nanmean(cs[[11, 0]], 0) - np.nanmean(cs[[4, 5]], 0),
             "august_change_exp": clim[7] - mj,
             "peak_month": (np.nanargmax(np.where(np.isfinite(clim), clim, -1), 0) + 1).astype("float32"),
             "ndvi_record_mean": np.nanmean(N, 0)}
    prods["peak_month"][~np.isfinite(clim).any(0)] = np.nan
    p = dict(prof); p.update(dtype="float32", nodata=-9999, compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    for k, a in prods.items():
        a = np.atleast_3d(a) if a.ndim == 2 else a
        a = a[None] if a.ndim == 2 else (a if a.shape[0] in (1, 12) and a.ndim == 3 and a.shape[0] < a.shape[1] else np.moveaxis(a, -1, 0))
        out = np.where(np.isfinite(a), a, -9999).astype("float32"); p.update(count=out.shape[0])
        with rasterio.open(PROD / f"{k}.tif", "w", **p) as d: d.write(out)
        print("wrote", k, out.shape)
    with rasterio.open(f"{G}/wg_static.tif") as s:
        p2 = dict(s.profile); p2.update(compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(PROD / "static.tif", "w", **p2) as d: d.write(s.read()); d.descriptions = s.descriptions
    # station climatologies (3 by 3 cells around each station) and ground soil moisture
    ins = pd.read_csv(ROOT / "data" / "insitu" / "walnut_gulch_insitu_daily_2019_2026.csv", parse_dates=["date"])
    ins["m"] = ins.date.dt.month; yr = np.array([int(n[1:5]) for n in names]); ins["y"] = ins.date.dt.year
    st = {}
    for sid, (lab, lat, lon, x, y, col) in STATIONS.items():
        c, r = int((x - prof["transform"].c) / 100), int((prof["transform"].f - y) / 100)
        w3 = np.nanmean(Wp[:, r-1:r+2, c-1:c+2].reshape(len(mon), -1), 1); s3 = np.nanmean(S[:, r-1:r+2, c-1:c+2].reshape(len(mon), -1), 1)
        g = ins.groupby(["y", "m"])[col].agg(["mean", "count"]); g = g[g["count"] >= 20]["mean"]
        df = pd.DataFrame({"m": mon, "y": yr, "W": w3, "STR": s3}); df["sm"] = [g.get(t, np.nan) for t in zip(df.y, df.m)]; df = df.dropna()
        cl = df.groupby("m")[["sm", "W", "STR"]].mean()
        st[sid] = {"name": lab, "lat": lat, "lon": lon, "months": int(len(df)),
                   "sm": [round(float(v), 2) for v in cl.sm], "W": [round(float(v), 3) for v in cl.W], "STR": [round(float(v), 3) for v in cl.STR]}
    json.dump(st, open(PROD / "stations_climatology.json", "w"), indent=1)

def lut(name, n=256):
    cm = colormaps[name].resampled(n); return [[int(round(c * 255)) for c in cm(i)[:3]] for i in range(n)]

LAYERS = [
    ("climatology", "climatology_12months", None, "Wetness", "Monthly wetness (W)", "relative (0 to 1)",
     "Mean W for each calendar month, January 2019 to November 2026, with the valid local exponential edges. Use the month ribbon.", "YlGnBu", (0, 1), 3, "continuous"),
    ("winter_excess", "winter_excess_exp", 1, "Winter excess", "Winter excess, exponential edges", "relative wetness",
     "December–January minus May–June W with one pooled pair of exponential edges. Ground soil moisture rose about as much in winter as in August at both stations, but W rose far more in winter.", "RdBu", (-0.6, 0.6), 3, "continuous"),
    ("august_change", "august_change_exp", 1, "Winter excess", "August change, exponential edges", "relative wetness",
     "August minus May–June W. The monsoon wets the soil, yet W barely rises: the seasonal cycle of W follows the sun, not the ground.", "RdBu", (-0.6, 0.6), 3, "continuous"),
    ("winter_excess_season", "winter_excess_season", 1, "Winter excess", "Winter excess, season-specific edges", "relative wetness",
     "The same difference with separate winter and March-to-October exponential edges. The excess shrinks by construction, because each season is rescaled to its own envelope.", "RdBu", (-0.6, 0.6), 3, "continuous"),
    ("peak_month", "peak_month", 1, "Wetness", "Peak month of W", "month",
     "Calendar month with the highest climatological W.", "months", (1, 12), 0, "month"),
    ("ndvi_mean", "ndvi_record_mean", 1, "Vegetation and terrain", "Mean NDVI", "NDVI",
     "Record-mean Sentinel-2 NDVI: semi-arid grass and shrub, with mesquite along the San Pedro River.", "YlGn", (0, 0.5), 3, "continuous"),
    ("elevation", "static", 1, "Vegetation and terrain", "Elevation", "m", "Copernicus DEM elevation on the 100 m grid.", "terrain", (1000, 2500), 0, "continuous"),
    ("slope", "static", 2, "Vegetation and terrain", "Slope", "degrees", "Slope from the DEM. Statistics use low-slope cells (8° or less).", "cividis", (0, 30), 1, "continuous"),
]

def stage2():
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(PROD / "ndvi_record_mean.tif") as s: crs, tf, Wd, Hd, b = s.crs, s.transform, s.width, s.height, s.bounds
    dtf, dW, dH = calculate_default_transform(crs, "EPSG:3857", Wd, Hd, *b)
    merc = (dtf.c, dtf.f + dtf.e * dH, dtf.c + dtf.a * dW, dtf.f); ll = transform_bounds("EPSG:3857", "EPSG:4326", *merc)
    def warp(name, band):
        with rasterio.open(PROD / f"{name}.tif") as s: a = s.read(band).astype("float32"); nd = s.nodata
        a[(a == nd) | ~np.isfinite(a)] = np.nan; d = np.full((dH, dW), np.nan, "float32")
        reproject(a, d, src_transform=tf, src_crs=crs, dst_transform=dtf, dst_crs="EPSG:3857", resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        return d
    def encode(arr, fname, decimals=0):
        v = arr[np.isfinite(arr)]; lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
        step = 0.5 * 10.0 ** (-decimals); step = max(step, (hi - lo) / 65534)
        code = np.zeros(arr.shape, "uint32"); ok = np.isfinite(arr); code[ok] = np.round((arr[ok] - lo) / step).astype("uint32") + 1
        rgba = np.zeros(arr.shape + (4,), "uint8"); rgba[..., 0] = code >> 8; rgba[..., 1] = code & 255; rgba[..., 3] = 255
        Image.fromarray(rgba, "RGBA").save(OUT / fname, optimize=True); return {"file": fname, "lo": lo, "step": step}
    meta = {"width": dW, "height": dH, "merc_bounds": merc, "latlng_bounds": [[ll[1], ll[0]], [ll[3], ll[2]]], "pixel_m": dtf.a,
            "layers": [], "hidden": {}, "colormaps": {}}
    cm = set()
    for lid, name, band, group, title, units, desc, cmap, rng, dec, kind in LAYERS:
        enc = {"bands": [encode(warp(name, m), f"{lid}_{m:02d}.png", dec) for m in range(1, 13)]} if band is None else encode(warp(name, band), f"{lid}.png", dec)
        if kind == "continuous": cm.add(cmap)
        meta["layers"].append({"id": lid, "group": group, "title": title, "units": units, "desc": desc, "cmap": cmap, "range": list(rng), "decimals": dec, "kind": kind, **enc})
        print("encoded", lid)
    meta["colormaps"] = {c: lut(c) for c in sorted(cm)}
    with rasterio.open(PROD / "static.tif") as s: slope = s.read(2); bw = s.read(5)
    with rasterio.open(PROD / "ndvi_record_mean.tif") as s: nd = s.read(1)
    with rasterio.open(PROD / "climatology_12months.tif") as s: cl = s.read().astype("float64"); cl[cl == -9999] = np.nan
    low = (slope <= 8) & (bw < 0.2); veg = low & (nd >= 0.25) & (nd != -9999)
    st = json.load(open(PROD / "stations_climatology.json"))
    sm = np.nanmean([st[k]["sm"] for k in st], 0)
    meta["series"] = {"all_low_slope": [round(float(np.nanmedian(b[low])), 4) for b in cl], "ndvi_ge_025": [round(float(np.nanmedian(b[veg])), 4) for b in cl],
                      "ground_sm": [round(float(v), 2) for v in sm], "n_all": int(np.isfinite(cl[0][low]).sum()), "n_veg": int(np.isfinite(cl[0][veg]).sum())}
    R = json.load(open(ROOT / "results" / "walnut_gulch" / "walnut_gulch_valid_trapezoid.json"))
    for k in st:
        st[k]["stats"] = {"r_single": {"scan2026": 0.30, "crn53132": 0.36}[k], "winter_residual": {"scan2026": 0.40, "crn53132": 0.46}[k],
                          "sm_winter_change": {"scan2026": 6.7, "crn53132": 5.9}[k], "sm_august_change": {"scan2026": 7.2, "crn53132": 5.0}[k]}
    meta["stations"] = st
    meta["aoi"] = json.load(open(ROOT / "params" / "walnut_gulch_aoi.geojson"))
    json.dump(meta, open(OUT / "meta.json", "w"), separators=(",", ":"))
    print("grid", dW, dH, round(dtf.a, 1), "m; series", meta["series"])

if __name__ == "__main__":
    if G: stage1()
    stage2()
