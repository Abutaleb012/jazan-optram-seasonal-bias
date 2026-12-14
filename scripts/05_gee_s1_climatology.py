"""Sentinel-1 C-band radar monthly climatology for the Jazan study area (Google Earth Engine).

Purpose: an independent check of the OPTRAM winter peak. Radar backscatter does not depend on
sun angle, fog or cloud, and with a fixed set of orbits the terrain geometry is the same in every
month, so a winter-minus-summer difference in VV reflects surface (soil and canopy) change only.

Stages:
  probe   scene counts by orbit direction over the AOI (choose --orbit from this)
  export  one GeoTIFF per calendar month on the existing 250 m grid, bands VV_mm, VH_mm
          (mean backscatter in dB, averaged in linear power) and N_mm (scenes in that month);
          stack the 12 files into the 36-band climatology before script 06

Usage:
  python 05_gee_s1_climatology.py probe  --project urban-heat-island-jazan
  python 05_gee_s1_climatology.py export --project urban-heat-island-jazan --orbit ASCENDING

Choose ASCENDING when it has enough scenes: the ascending pass is at about 18:00 local time,
when dew is absent. The descending pass (about 06:00 local) can record dawn dew as wetness.
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path

import ee

S1_ID = "COPERNICUS/S1_GRD"
GRID_CRS = "EPSG:32638"
GRID_TRANSFORM = [250, 0, 122250, 0, -250, 1999000]
GRID_BOUNDS = [122250, 1812000, 323250, 1999000]
NODATA = -9999


def load_aoi(path):
    gj = json.loads(Path(path).read_text())
    geom = gj["features"][0]["geometry"] if gj.get("type") == "FeatureCollection" else gj
    return ee.Geometry(geom)


def s1_base(aoi, start, end):
    return (ee.ImageCollection(S1_ID)
            .filterBounds(aoi)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))


def to_linear(img):
    vv = img.select("VV")
    ok = vv.gt(-30)                                   # drop residual border/no-signal pixels
    lin = img.select(["VV", "VH"]).multiply(math.log(10) / 10).exp().updateMask(ok)   # dB -> linear, keeps band names
    return lin.copyProperties(img, ["system:time_start"])


def stage_probe(args, aoi):
    base = s1_base(aoi, args.start, args.end)
    out = {}
    for p in ["ASCENDING", "DESCENDING"]:
        c = base.filter(ee.Filter.eq("orbitProperties_pass", p))
        n = c.size()
        orbits = c.aggregate_array("relativeOrbitNumber_start").distinct().sort()
        out[p] = {"scenes": n, "relative_orbits": orbits}
    res = ee.Dictionary({k: ee.Dictionary(v) for k, v in out.items()}).getInfo()
    print(json.dumps(res, indent=1))
    return {"orbit_counts": res}


def stage_export(args, aoi):
    """One task per calendar month (VV, VH, N) to stay inside Earth Engine's per-tile memory limit.

    The first version stacked all 12 months at 10 m in one image and failed with
    "User memory limit exceeded". Averaging from 20 m instead of 10 m cuts the pixels read per
    250 m cell by four, a smaller shardSize cuts the tile size, and one month per task keeps
    each computation small. The 12 files are stacked into the 36-band climatology afterwards.
    """
    base = s1_base(aoi, args.start, args.end).filter(ee.Filter.eq("orbitProperties_pass", args.orbit)).map(to_linear)
    months = [int(m) for m in args.months.split(",")]
    region = ee.Geometry.Rectangle(GRID_BOUNDS, proj=GRID_CRS, geodesic=False)
    tasks = {}
    for m in months:
        c = base.filter(ee.Filter.calendarRange(m, m, "month"))
        mean = c.mean().setDefaultProjection(crs=GRID_CRS, scale=args.src_scale)
        agg = mean.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)   # linear power mean
        db = agg.log10().multiply(10)
        img = ee.Image.cat([db.select("VV").rename(f"VV_{m:02d}"),
                            db.select("VH").rename(f"VH_{m:02d}"),
                            ee.Image.constant(c.size()).toFloat().rename(f"N_{m:02d}")]).toFloat().unmask(NODATA)
        name = f"jazan_s1_{args.orbit.lower()}_month{m:02d}_{args.start[:4]}_{args.end[:4]}"
        task = ee.batch.Export.image.toDrive(
            image=img, description=name, folder=args.drive_folder, fileNamePrefix=name,
            region=region, crs=GRID_CRS, crsTransform=GRID_TRANSFORM, maxPixels=1e10,
            shardSize=args.shard, fileFormat="GeoTIFF", formatOptions={"cloudOptimized": True})
        task.start()
        tasks[name] = task.id
        print("Started", name, task.id)
    return {"tasks": tasks, "orbit": args.orbit, "source_scale_m": args.src_scale, "shardSize": args.shard}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "export"])
    p.add_argument("--project", required=True)
    p.add_argument("--aoi", default="jazan_aoi.geojson")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2026-12-01")
    p.add_argument("--orbit", default="ASCENDING", choices=["ASCENDING", "DESCENDING"])
    p.add_argument("--drive-folder", default="jazan_optram_gee")
    p.add_argument("--months", default="1,2,3,4,5,6,7,8,9,10,11,12", help="calendar months to export, comma-separated")
    p.add_argument("--src-scale", type=float, default=20, help="scale (m) at which scenes are averaged before reduceResolution")
    p.add_argument("--shard", type=int, default=64, help="export shardSize in pixels (smaller uses less memory per tile)")
    a = p.parse_args()
    ee.Initialize(project=a.project)
    aoi = load_aoi(a.aoi)
    run = {"probe": stage_probe, "export": stage_export}[a.stage](a, aoi)
    prov = {"stage": a.stage, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "earthengine_api_version": ee.__version__, "project": a.project, "collection": S1_ID,
            "filters": "IW mode, VV+VH; VV > -30 dB", "period": [a.start, a.end],
            "aggregation": f"calendar-month mean over all years in linear power at {a.src_scale:g} m, reduceResolution mean to 250 m, then dB; one export per month",
            "grid": {"crs": GRID_CRS, "crsTransform": GRID_TRANSFORM, "nodata": NODATA}, **run}
    out = Path(f"provenance_s1_{a.stage}_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
    out.write_text(json.dumps(prov, indent=2, default=str))
    print("Provenance written to", out)


if __name__ == "__main__":
    main()
