"""Monthly Sentinel-2 OPTRAM time series for the Jazan study area (Google Earth Engine).

Stages (run in order):
  probe   tiny interactive checks: clear-scene counts per month for one year, band scale
  sample  export NDVI/STR samples from every monthly composite (CSV) for pooled edge fitting
  export  apply ONE fixed trapezoid (from 02_fit_optram_edges.py) to every month and export
          monthly OPTRAM, NDVI and valid-fraction stacks, plus CHIRPS v3 and SMAP L4 monthly
          stacks, all on the existing 250 m analysis grid (EPSG:32638)

Why this differs from the original assessment:
  * Indices are computed per scene and THEN composited (monthly median of NDVI and of STR),
    so bands from different dates are never mixed in one index.
  * One pooled trapezoid is fitted across all months and years, so OPTRAM values are
    comparable through time (the per-period edges used before were not).
  * S2_SR_HARMONIZED removes the 2022 processing-baseline offset that forced 2022 out.

Usage:
  python 01_gee_monthly_optram.py probe  --project MY_PROJECT --aoi jazan_aoi.geojson --year 2024
  python 01_gee_monthly_optram.py sample --project MY_PROJECT --aoi jazan_aoi.geojson
  python 01_gee_monthly_optram.py export --project MY_PROJECT --aoi jazan_aoi.geojson --edges optram_edges_pooled.json
Outputs go to Google Drive (folder --drive-folder). A provenance JSON is written locally per stage.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import ee

# --------------------------------------------------------------------------- configuration
S2_ID = "COPERNICUS/S2_SR_HARMONIZED"
CSP_ID = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
WC_ID = "ESA/WorldCover/v200"                       # 2021 map
CHIRPS_ID = "UCSB-CHC/CHIRPS/V3/DAILY_RNL"           # CHIRPS v3 daily (ERA5 disaggregation)
SMAP_ID = "NASA/SMAP/SPL4SMGP/008"                   # SMAP L4 3-hourly, ~11 km in GEE
CS_BAND, CS_THRESHOLD = "cs_cdf", 0.60               # Cloud Score+ clear-sky threshold

# The existing 250 m analysis grid (matches every raster in the assessment package)
GRID_CRS = "EPSG:32638"
GRID_TRANSFORM = [250, 0, 122250, 0, -250, 1999000]
GRID_BOUNDS = [122250, 1812000, 323250, 1999000]     # xmin, ymin, xmax, ymax (804 x 748 cells)
WORK_SCALE = 20                                      # index computation scale (m)
NODATA = -9999


def month_list(start, end):
    """Client-side list of (year, month) from start 'YYYY-MM' to end 'YYYY-MM' inclusive."""
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def load_aoi(path):
    gj = json.loads(Path(path).read_text())
    geom = gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj
    return ee.Geometry(geom)


def grid_region():
    return ee.Geometry.Rectangle(GRID_BOUNDS, proj=GRID_CRS, geodesic=False)


# --------------------------------------------------------------------------- Sentinel-2
def s2_scene_indices(img):
    """Per-scene indices after Cloud Score+ masking. Reflectance = DN / 10000 (harmonized)."""
    img = img.updateMask(img.select(CS_BAND).gte(CS_THRESHOLD))
    r = img.select(["B3", "B4", "B8", "B11", "B12"]).divide(10000)
    swir2 = r.select("B12")
    ndvi = r.normalizedDifference(["B8", "B4"]).rename("ndvi")
    str_ = swir2.multiply(-1).add(1).pow(2).divide(swir2.multiply(2)).rename("str")
    mndwi = r.normalizedDifference(["B3", "B11"]).rename("mndwi")
    out = ndvi.addBands(str_).addBands(mndwi).updateMask(swir2.gt(0.001))
    return out.copyProperties(img, ["system:time_start"])


def s2_collection(aoi):
    csp = ee.ImageCollection(CSP_ID)
    return (ee.ImageCollection(S2_ID)
            .filterBounds(aoi)
            .linkCollection(csp, [CS_BAND]))


def empty_indices():
    """Fully masked placeholder (built after ee.Initialize, never at import time)."""
    return (ee.Image.constant([0, 0, 0]).rename(["ndvi", "str", "mndwi"])
            .toFloat().updateMask(ee.Image(0)))


def monthly_indices(base, y, m):
    """Monthly median of per-scene indices; a fully masked placeholder when no scene exists."""
    start = ee.Date.fromYMD(y, m, 1)
    col = base.filterDate(start, start.advance(1, "month")).map(s2_scene_indices)
    n = col.size()
    comp = ee.Image(ee.Algorithms.If(n.gt(0), col.median().toFloat(), empty_indices()))
    return comp.set({"year": y, "month": m, "n_scenes": n})


def landcover_keep():
    """Exclude built-up (50), water (80), wetland (90), mangrove (95) from edge sampling."""
    wc = ee.ImageCollection(WC_ID).first().select("Map")
    return wc.neq(50).And(wc.neq(80)).And(wc.neq(90)).And(wc.neq(95))


def optram_from(comp, e):
    nd, st = comp.select("ndvi"), comp.select("str")
    dry = nd.multiply(e["dry_slope"]).add(e["dry_intercept"])
    wet = nd.multiply(e["wet_slope"]).add(e["wet_intercept"])
    w = st.subtract(dry).divide(wet.subtract(dry)).clamp(0, 1)
    return w.updateMask(comp.select("mndwi").lt(0)).rename("optram")   # open water removed


def to_grid(img):
    """Average 20 m pixels into the 250 m grid cells (mean of valid sub-pixels)."""
    return (img.setDefaultProjection(crs=GRID_CRS, scale=WORK_SCALE)
               .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024))


def stack(images, names):
    out = images[0].rename(names[0])
    for im, nm in zip(images[1:], names[1:]):
        out = out.addBands(im.rename(nm))
    return out


def export_image(img, name, folder, unmask=True):
    if unmask:
        img = img.unmask(NODATA)
    task = ee.batch.Export.image.toDrive(
        image=img.toFloat(), description=name, folder=folder, fileNamePrefix=name,
        region=grid_region(), crs=GRID_CRS, crsTransform=GRID_TRANSFORM,
        maxPixels=1e10, fileFormat="GeoTIFF", formatOptions={"cloudOptimized": True})
    task.start()
    return task.id


# --------------------------------------------------------------------------- stages
def stage_probe(args, aoi):
    base = s2_collection(aoi)
    counts = []
    for m in range(1, 13):
        start = ee.Date.fromYMD(args.year, m, 1)
        counts.append(base.filterDate(start, start.advance(1, "month")).size())
    n = ee.List(counts).getInfo()                       # 12 small integers
    print(f"S2 scenes intersecting AOI per month, {args.year}:", dict(zip(range(1, 13), n)))
    first = ee.Image(base.first())
    print("B12 nominal scale (m):", first.select("B12").projection().nominalScale().getInfo())
    print("Bands:", first.bandNames().getInfo())
    return {"scene_counts": dict(zip(range(1, 13), n))}


def stage_sample(args, aoi):
    base = s2_collection(aoi)
    keep = landcover_keep()
    fcs = []
    for i, (y, m) in enumerate(month_list(args.start, args.end)):
        comp = monthly_indices(base, y, m)
        comp = comp.updateMask(keep).updateMask(comp.select("mndwi").lt(0))
        fc = (comp.select(["ndvi", "str"])
                  .sample(region=aoi, scale=WORK_SCALE,
                          numPixels=args.samples_per_month, seed=1000 + i,
                          tileScale=8, geometries=False)
                  .map(lambda f, y=y, m=m: f.set({"year": y, "month": m})))
        fcs.append(fc)
    allfc = ee.FeatureCollection(fcs).flatten()
    name = f"jazan_optram_edge_samples_{args.start}_{args.end}".replace("-", "")
    task = ee.batch.Export.table.toDrive(collection=allfc, description=name, folder=args.drive_folder,
                                         fileNamePrefix=name, fileFormat="CSV",
                                         selectors=["year", "month", "ndvi", "str"])
    task.start()
    print("Started", name, task.id)
    return {"tasks": {name: task.id}, "samples_per_month": args.samples_per_month,
            "edge_sampling_excludes": "WorldCover 2021 classes 50, 80, 90, 95; MNDWI >= 0"}


def stage_export(args, aoi):
    e = json.loads(Path(args.edges).read_text())["pooled"]
    base = s2_collection(aoi)
    months = month_list(args.start, args.end)
    tasks = {}
    years = sorted({y for y, _ in months})
    for y in years:
        ym = [(yy, mm) for yy, mm in months if yy == y]
        names = [f"m{yy}_{mm:02d}" for yy, mm in ym]
        comps = [monthly_indices(base, yy, mm) for yy, mm in ym]
        opt = [optram_from(c, e) for c in comps]
        products = {
            "optram": [to_grid(o) for o in opt],
            "ndvi": [to_grid(c.select("ndvi")) for c in comps],
            # fraction of 20 m sub-pixels with a valid OPTRAM value in each 250 m cell
            "validfrac": [to_grid(o.mask().unmask(0).rename("v")) for o in opt],
        }
        for prod, imgs in products.items():
            name = f"jazan_{prod}_monthly_{y}"
            tasks[name] = export_image(stack(imgs, names), name, args.drive_folder,
                                       unmask=(prod != "validfrac"))
            print("Started", name, tasks[name])

    # Climate and reference soil moisture, same months, same grid
    names = [f"m{y}_{m:02d}" for y, m in months]
    rain, smap = [], []
    empty1 = ee.Image.constant(0).toFloat().updateMask(ee.Image(0))
    for y, m in months:
        start = ee.Date.fromYMD(y, m, 1)
        end = start.advance(1, "month")
        c = ee.ImageCollection(CHIRPS_ID).filterDate(start, end).select("precipitation")
        rain.append(ee.Image(ee.Algorithms.If(c.size().gt(0), c.sum().toFloat(), empty1)).resample("bilinear"))
        s = ee.ImageCollection(SMAP_ID).filterDate(start, end).select("sm_surface")
        smap.append(ee.Image(ee.Algorithms.If(s.size().gt(0), s.mean().toFloat(), empty1)))   # nearest: keeps 11 km cells
    for prod, imgs in {"chirps_mm": rain, "smap_sm_surface": smap}.items():
        name = f"jazan_{prod}_monthly_{args.start}_{args.end}".replace("-", "")
        tasks[name] = export_image(stack(imgs, names), name, args.drive_folder)
        print("Started", name, tasks[name])
    return {"tasks": tasks, "edges_used": e}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "sample", "export"])
    p.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    p.add_argument("--aoi", default="jazan_aoi.geojson")
    p.add_argument("--start", default="2019-01")
    p.add_argument("--end", default="2026-11")
    p.add_argument("--year", type=int, default=2024, help="probe stage only")
    p.add_argument("--samples-per-month", type=int, default=1500)
    p.add_argument("--edges", default="optram_edges_pooled.json", help="export stage only")
    p.add_argument("--drive-folder", default="jazan_optram_gee")
    args = p.parse_args()

    ee.Initialize(project=args.project)
    aoi = load_aoi(args.aoi)
    run = {"probe": stage_probe, "sample": stage_sample, "export": stage_export}[args.stage](args, aoi)

    prov = {
        "stage": args.stage, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "earthengine_api_version": ee.__version__, "project": args.project,
        "collections": {"sentinel2": S2_ID, "cloud_score_plus": CSP_ID, "worldcover": WC_ID,
                        "chirps": CHIRPS_ID, "smap": SMAP_ID},
        "period": [args.start, args.end],
        "cloud_mask": f"Cloud Score+ {CS_BAND} >= {CS_THRESHOLD}",
        "indices": "per scene: NDVI(B8,B4); STR=(1-B12)^2/(2*B12); MNDWI(B3,B11); monthly median of each",
        "optram": "(STR-STR_dry)/(STR_wet-STR_dry), clamp 0-1, open water (MNDWI>=0) masked; one pooled trapezoid",
        "aggregation": f"computed at {WORK_SCALE} m in {GRID_CRS}, reduceResolution mean to 250 m",
        "grid": {"crs": GRID_CRS, "crsTransform": GRID_TRANSFORM, "bounds": GRID_BOUNDS, "nodata": NODATA},
        "chirps_resampling": "monthly sum of daily, bilinear", "smap": "monthly mean of 3-hourly sm_surface, nearest",
        **run,
    }
    out = Path(f"provenance_{args.stage}_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
    out.write_text(json.dumps(prov, indent=2, default=str))
    print("Provenance written to", out)


if __name__ == "__main__":
    main()
