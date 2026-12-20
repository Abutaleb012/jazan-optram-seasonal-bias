"""Second test area: Walnut Gulch and the upper San Pedro valley, Arizona (Google Earth Engine).

The same Sentinel-2 processing as for Jazan (scripts 01 and 15), applied to a 3,700 km2 box around the
USDA-ARS Walnut Gulch Experimental Watershed, which contains two ground soil-moisture stations with
records through 2026: SCAN 2026 "Walnut Gulch #1" and USCRN 53132 "Elgin 5 S".

Stages (run probe first; then sample, stack, clim and pickpoints together; then points):
  probe       scene counts per month for one year, tiles, band names (interactive, tiny)
  sample      NDVI/STR samples from every monthly composite (CSV) for edge fitting
  stack       monthly NDVI, STR and valid-fraction stacks on a 100 m grid, one image per product and year
  clim        monthly CHIRPS v3 and SMAP L4 on the same grid
  static      elevation, slope and WorldCover fractions on the same grid
  pickpoints  120 fixed points in each of four record-median NDVI classes on slopes of 8 deg or less,
              exported to an Earth Engine asset (and to Drive as a record)
  points      every Sentinel-2 scene 2019-2026 at the fixed points (20 m pixel) and at the two stations
              (mean over a buffer): B4, B8, B8A, B11, B12, Level-1C B12, Cloud Score+, sun and view angles

Usage (from the optram_monthly folder, with the same .venv):
  python 19_gee_walnut_gulch.py probe      --project urban-heat-island-jazan
  python 19_gee_walnut_gulch.py sample     --project urban-heat-island-jazan
  python 19_gee_walnut_gulch.py stack      --project urban-heat-island-jazan
  python 19_gee_walnut_gulch.py clim       --project urban-heat-island-jazan
  python 19_gee_walnut_gulch.py pickpoints --project urban-heat-island-jazan
  python 19_gee_walnut_gulch.py points     --project urban-heat-island-jazan     (after pickpoints finishes)
Outputs go to the Drive folder --drive-folder (default walnut_gulch_gee). A provenance JSON is written per stage.
"""
import argparse, datetime as dt, importlib.util, json
from pathlib import Path
import ee

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s01", HERE / "01_gee_monthly_optram.py")
S01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S01)

L1C_ID = "COPERNICUS/S2_HARMONIZED"
DEM_ID = "COPERNICUS/DEM/GLO30"            # superseded by GLO30_2024_1; kept for the points already picked
# 100 m grid in WGS 84 / UTM zone 12N covering -110.62 to -109.85 E, 31.50 to 31.95 N (734 x 505 cells)
GRID_CRS = "EPSG:32612"
GRID_TRANSFORM = [100, 0, 535900, 0, -100, 3535500]
GRID_BOUNDS = [535900, 3485000, 609300, 3535500]
NDVI_BREAKS = [0.15, 0.25, 0.40]          # classes: < 0.15, 0.15-0.25, 0.25-0.40, >= 0.40
PER_CLASS = 120

# point the shared helpers of script 01 at this grid
S01.GRID_CRS, S01.GRID_TRANSFORM, S01.GRID_BOUNDS = GRID_CRS, GRID_TRANSFORM, GRID_BOUNDS


def load_fc(path):
    gj = json.loads(Path(path).read_text())
    return ee.FeatureCollection([ee.Feature(ee.Geometry(f["geometry"]), f["properties"]) for f in gj["features"]])


def stage_probe(args, aoi):
    base = S01.s2_collection(aoi)
    n = ee.List([base.filterDate(ee.Date.fromYMD(args.year, m, 1), ee.Date.fromYMD(args.year, m, 1).advance(1, "month")).size()
                 for m in range(1, 13)]).getInfo()
    tiles = base.filterDate(f"{args.year}-01-01", f"{args.year + 1}-01-01").aggregate_array("MGRS_TILE").distinct().getInfo()
    l1c = ee.ImageCollection(L1C_ID).filterBounds(aoi).filterDate(f"{args.year}-01-01", f"{args.year + 1}-01-01").size().getInfo()
    print("Scenes per month", args.year, dict(zip(range(1, 13), n)))
    print("MGRS tiles:", tiles, " L1C scenes:", l1c)
    return {"scene_counts": dict(zip(range(1, 13), n)), "tiles": tiles, "l1c_scenes": l1c}


def stage_sample(args, aoi):
    base = S01.s2_collection(aoi); keep = S01.landcover_keep(); fcs = []
    for i, (y, m) in enumerate(S01.month_list(args.start, args.end)):
        comp = S01.monthly_indices(base, y, m)
        comp = comp.updateMask(keep).updateMask(comp.select("mndwi").lt(0))
        fcs.append(comp.select(["ndvi", "str"]).sample(region=aoi, scale=S01.WORK_SCALE, numPixels=args.samples_per_month,
                                                      seed=2000 + i, tileScale=8, geometries=False)
                   .map(lambda f, y=y, m=m: f.set({"year": y, "month": m})))
    name = f"wg_optram_edge_samples_{args.start}_{args.end}".replace("-", "")
    task = ee.batch.Export.table.toDrive(collection=ee.FeatureCollection(fcs).flatten(), description=name, folder=args.drive_folder,
                                         fileNamePrefix=name, fileFormat="CSV", selectors=["year", "month", "ndvi", "str"])
    task.start(); print("Started", name, task.id)
    return {"tasks": {name: task.id}, "samples_per_month": args.samples_per_month}


def stage_stack(args, aoi):
    base = S01.s2_collection(aoi); keep_water = lambda c: c.updateMask(c.select("mndwi").lt(0))
    months = S01.month_list(args.start, args.end); tasks = {}
    for y in sorted({y for y, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]
        names = [f"m{yy}_{mm:02d}" for yy, mm in ym]
        comps = [keep_water(S01.monthly_indices(base, yy, mm)) for yy, mm in ym]
        prods = {"ndvi": [S01.to_grid(c.select("ndvi")) for c in comps],
                 "str": [S01.to_grid(c.select("str")) for c in comps],
                 "validfrac": [S01.to_grid(c.select("str").mask().unmask(0).rename("v")) for c in comps]}
        for prod, imgs in prods.items():
            name = f"wg_{prod}_monthly_{y}"
            tasks[name] = S01.export_image(S01.stack(imgs, names), name, args.drive_folder, unmask=(prod != "validfrac"))
            print("Started", name, tasks[name])
    return {"tasks": tasks, "note": "monthly median of per-scene NDVI and STR at 20 m, mean to 100 m; open water masked"}


def stage_clim(args, aoi):
    months = S01.month_list(args.start, args.end); names = [f"m{y}_{m:02d}" for y, m in months]
    empty1 = ee.Image.constant(0).toFloat().updateMask(ee.Image(0)); rain, smap = [], []
    for y, m in months:
        s0 = ee.Date.fromYMD(y, m, 1); s1 = s0.advance(1, "month")
        c = ee.ImageCollection(S01.CHIRPS_ID).filterDate(s0, s1).select("precipitation")
        rain.append(ee.Image(ee.Algorithms.If(c.size().gt(0), c.sum().toFloat(), empty1)).resample("bilinear"))
        s = ee.ImageCollection(S01.SMAP_ID).filterDate(s0, s1).select("sm_surface")
        smap.append(ee.Image(ee.Algorithms.If(s.size().gt(0), s.mean().toFloat(), empty1)))
    tasks = {}
    for prod, imgs in {"chirps_mm": rain, "smap_sm_surface": smap}.items():
        name = f"wg_{prod}_monthly_{args.start}_{args.end}".replace("-", "")
        tasks[name] = S01.export_image(S01.stack(imgs, names), name, args.drive_folder); print("Started", name, tasks[name])
    return {"tasks": tasks}


def stage_static(args, aoi):
    dem = ee.ImageCollection(DEM_ID).select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    slope = ee.Terrain.slope(dem)
    wc = ee.ImageCollection(S01.WC_ID).first().select("Map")
    img = (dem.rename("elevation").addBands(slope.rename("slope"))
           .addBands(wc.eq(40).rename("cropland_frac")).addBands(wc.eq(10).rename("tree_frac"))
           .addBands(wc.eq(50).Or(wc.eq(80)).rename("built_water_frac")))
    img = img.setDefaultProjection(crs="EPSG:4326", scale=30).reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
    name = "wg_static"
    tid = S01.export_image(img, name, args.drive_folder); print("Started", name, tid)
    return {"tasks": {name: tid}, "bands": ["elevation", "slope", "cropland_frac", "tree_frac", "built_water_frac"]}


def stage_pickpoints(args, aoi):
    base = S01.s2_collection(aoi).filterDate("2019-01-01", "2026-12-01").map(S01.s2_scene_indices)
    ndvi = base.select("ndvi").median()
    dem = ee.ImageCollection(DEM_ID).select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    slope = ee.Terrain.slope(dem)
    cls = (ndvi.gte(NDVI_BREAKS[0]).add(ndvi.gte(NDVI_BREAKS[1])).add(ndvi.gte(NDVI_BREAKS[2]))
           .updateMask(slope.lte(8)).updateMask(S01.landcover_keep()).rename("cls").toInt())
    pts = cls.addBands(ndvi.rename("ndvi_med")).stratifiedSample(
        numPoints=PER_CLASS, classBand="cls", region=aoi, scale=20, seed=19, geometries=True, tileScale=8)
    pts = pts.map(lambda f: f.set({"pid": f.id(),
                                   "stratum": ee.String("ndvi_class_").cat(ee.Number(f.get("cls")).format("%d"))}))
    asset = f"projects/{args.project}/assets/wg_points"
    t1 = ee.batch.Export.table.toAsset(collection=pts, description="wg_points_asset", assetId=asset); t1.start()
    t2 = ee.batch.Export.table.toDrive(collection=pts, description="wg_points", folder=args.drive_folder, fileNamePrefix="wg_points",
                                       fileFormat="GeoJSON"); t2.start()
    print("Started wg_points (asset)", t1.id, "and (Drive)", t2.id)
    return {"tasks": {"wg_points_asset": t1.id, "wg_points": t2.id}, "asset": asset, "ndvi_breaks": NDVI_BREAKS,
            "per_class": PER_CLASS, "slope_max_deg": 8, "ndvi_median_period": "2019-01-01 to 2026-12-01"}


def stage_points(args, aoi):
    asset = f"projects/{args.project}/assets/wg_points"
    pts = ee.FeatureCollection(asset).map(lambda f: ee.Feature(f.geometry(), {"pid": f.get("pid"), "stratum": f.get("stratum"),
                                                                              "ndvi_med": f.get("ndvi_med")}))
    st = load_fc(args.stations).map(lambda f: ee.Feature(f.geometry().buffer(ee.Number(f.get("buffer_m"))),
                                                         {"pid": f.get("sid"), "stratum": "station", "ndvi_med": -1}))
    feats = pts.merge(st)
    toa = (ee.ImageCollection(L1C_ID).filterBounds(aoi).filterDate(args.scenes_start, args.scenes_end)
           .map(lambda i: i.select(["B12"], ["B12_toa"]).copyProperties(i, ["system:index"])))
    base = S01.s2_collection(aoi).filterDate(args.scenes_start, args.scenes_end).linkCollection(toa, ["B12_toa"])

    def per_scene(img):
        r = img.select(["B4", "B8", "B8A", "B11", "B12"]).divide(10000)
        t = ee.Image(ee.Algorithms.If(img.bandNames().contains("B12_toa"), img.select("B12_toa").divide(10000),
                                      ee.Image.constant(-1).rename("B12_toa")))
        im = r.addBands(t).addBands(img.select("cs_cdf"))
        fc = im.reduceRegions(collection=feats, reducer=ee.Reducer.mean(), scale=20, tileScale=4)
        props = {"date": img.date().format("YYYY-MM-dd"), "unit": img.get("SPACECRAFT_NAME"),
                 "sza": img.get("MEAN_SOLAR_ZENITH_ANGLE"), "saa": img.get("MEAN_SOLAR_AZIMUTH_ANGLE"),
                 "vza12": img.get("MEAN_INCIDENCE_ZENITH_ANGLE_B12"), "vaa12": img.get("MEAN_INCIDENCE_AZIMUTH_ANGLE_B12"),
                 "tile": img.get("MGRS_TILE")}
        return fc.map(lambda f: f.set(props))

    name = f"wg_scene_points_{args.scenes_start}_{args.scenes_end}".replace("-", "")
    sel = ["pid", "stratum", "ndvi_med", "date", "unit", "sza", "saa", "vza12", "vaa12", "tile",
           "B4", "B8", "B8A", "B11", "B12", "B12_toa", "cs_cdf"]
    task = ee.batch.Export.table.toDrive(collection=base.map(per_scene).flatten(), description=name, folder=args.drive_folder,
                                         fileNamePrefix=name, fileFormat="CSV", selectors=sel)
    task.start(); print("Started", name, task.id)
    return {"tasks": {name: task.id}, "points_asset": asset, "stations": args.stations, "reducer": "mean at 20 m (point = one pixel)"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "sample", "stack", "clim", "static", "pickpoints", "points"])
    p.add_argument("--project", required=True)
    p.add_argument("--aoi", default="walnut_gulch_aoi.geojson")
    p.add_argument("--stations", default="walnut_gulch_stations.geojson")
    p.add_argument("--start", default="2019-01"); p.add_argument("--end", default="2026-11")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--samples-per-month", type=int, default=1500)
    p.add_argument("--scenes-start", default="2019-01-01"); p.add_argument("--scenes-end", default="2026-12-01")
    p.add_argument("--drive-folder", default="walnut_gulch_gee")
    args = p.parse_args()
    ee.Initialize(project=args.project)
    aoi = S01.load_aoi(args.aoi)
    run = {"probe": stage_probe, "sample": stage_sample, "stack": stage_stack, "clim": stage_clim, "static": stage_static,
           "pickpoints": stage_pickpoints, "points": stage_points}[args.stage](args, aoi)
    prov = {"stage": args.stage, "site": "Walnut Gulch / upper San Pedro, Arizona",
            "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "earthengine_api_version": ee.__version__, "project": args.project,
            "collections": {"sentinel2_l2a": S01.S2_ID, "sentinel2_l1c": L1C_ID, "cloud_score_plus": S01.CSP_ID,
                            "worldcover": S01.WC_ID, "chirps": S01.CHIRPS_ID, "smap": S01.SMAP_ID, "dem": DEM_ID},
            "period": [args.start, args.end], "cloud_mask": f"Cloud Score+ {S01.CS_BAND} >= {S01.CS_THRESHOLD}",
            "grid": {"crs": GRID_CRS, "crsTransform": GRID_TRANSFORM, "bounds": GRID_BOUNDS, "nodata": S01.NODATA}, **run}
    out = Path(f"provenance_wg_{args.stage}_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
    out.write_text(json.dumps(prov, indent=2, default=str)); print("Provenance written to", out)


if __name__ == "__main__":
    main()
