"""Earth Engine runs requested by the reviewers (Paper 1 revision).

Stages:
  probe     satellite units per year, solar-angle properties, ERA5-Land availability (tiny getInfo calls)
  seasonal  monthly OPTRAM with SEASON-SPECIFIC edges (Nov-Feb vs other months) and with
            NON-WINTER edges for all months, plus monthly STR and the number of clear scenes
            per 250 m cell, on the same grid and months as script 01
  scenes    per-scene table at 720 fixed points (6 strata x 120): B4, B8, B12, NDVI, STR,
            Cloud Score+, satellite unit, solar zenith and azimuth, B12 view zenith, date.
            Used to regress B12/STR on solar geometry and to compare Sentinel-2A, 2B and 2C.
  era5      ERA5-Land monthly top-layer soil water, 2 m dew point and 2 m temperature

Usage (from the optram_monthly folder, venv active):
  python 07_gee_revision_runs.py probe    --project urban-heat-island-jazan
  python 07_gee_revision_runs.py seasonal --project urban-heat-island-jazan --edges optram_edges_seasonal.json
  python 07_gee_revision_runs.py scenes   --project urban-heat-island-jazan --points jazan_scene_points.geojson
  python 07_gee_revision_runs.py era5     --project urban-heat-island-jazan
Each stage writes a provenance JSON. Exports go to the Drive folder jazan_optram_gee.
"""
import argparse, datetime as dt, importlib.util, json
from pathlib import Path
import ee

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s01", HERE / "01_gee_monthly_optram.py")
S01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S01)

ERA5_ID = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
WINTER = (11, 12, 1, 2)


def stage_probe(args, aoi):
    base = S01.s2_collection(aoi)
    out = {}
    for y in (2019, 2023, 2024, 2025, 2026):
        c = base.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        out[y] = c.aggregate_histogram("SPACECRAFT_NAME").getInfo()
        print(y, "scenes by unit:", out[y])
    first = ee.Image(base.filterDate("2024-01-01", "2024-02-01").first())
    props = first.toDictionary(["MEAN_SOLAR_ZENITH_ANGLE", "MEAN_SOLAR_AZIMUTH_ANGLE",
                                "MEAN_INCIDENCE_ZENITH_ANGLE_B12", "SPACECRAFT_NAME", "MGRS_TILE"]).getInfo()
    print("Example scene properties:", props)
    e5 = ee.ImageCollection(ERA5_ID).filterDate("2019-01-01", "2027-01-01")
    last = ee.Date(e5.aggregate_max("system:time_start")).format("YYYY-MM").getInfo()
    print("ERA5-Land monthly: images", e5.size().getInfo(), "latest", last)
    return {"units_by_year": out, "example_scene": props, "era5_latest": last}


def stage_seasonal(args, aoi):
    E = json.loads(Path(args.edges).read_text())
    base = S01.s2_collection(aoi)
    months = S01.month_list(args.start, args.end)
    tasks = {}
    for y in sorted({yy for yy, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]
        names = [f"m{yy}_{mm:02d}" for yy, mm in ym]
        comps = [S01.monthly_indices(base, yy, mm) for yy, mm in ym]
        seas = [S01.optram_from(c, E["winter_NovFeb"] if mm in WINTER else E["nonwinter"]) for c, (_, mm) in zip(comps, ym)]
        nonw = [S01.optram_from(c, E["nonwinter"]) for c in comps]
        strv = [c.select("str").updateMask(c.select("mndwi").lt(0)) for c in comps]
        nclear = []
        for yy, mm in ym:
            start = ee.Date.fromYMD(yy, mm, 1)
            col = base.filterDate(start, start.advance(1, "month")).map(S01.s2_scene_indices)
            nclear.append(col.select("str").count().unmask(0).rename("n"))
        products = {"optram_season": [S01.to_grid(o) for o in seas],
                    "optram_nonwinter": [S01.to_grid(o) for o in nonw],
                    "str": [S01.to_grid(s) for s in strv],
                    "nclear": [S01.to_grid(n.toFloat()) for n in nclear]}
        for prod, imgs in products.items():
            name = f"jazan_{prod}_monthly_{y}"
            tasks[name] = S01.export_image(S01.stack(imgs, names), name, args.drive_folder)
            print("Started", name, tasks[name])
    return {"tasks": tasks, "edges": E, "winter_months": WINTER}


def stage_scenes(args, aoi):
    gj = json.loads(Path(args.points).read_text())
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(f["geometry"]["coordinates"]), f["properties"]) for f in gj["features"]])
    base = S01.s2_collection(aoi).filterDate(args.scenes_start, args.scenes_end)

    def per_scene(img):
        r = img.select(["B4", "B8", "B12"]).divide(10000)
        ndvi = r.normalizedDifference(["B8", "B4"]).rename("ndvi")
        b12 = r.select("B12")
        strv = b12.multiply(-1).add(1).pow(2).divide(b12.multiply(2)).rename("str")
        im = r.addBands(ndvi).addBands(strv).addBands(img.select("cs_cdf"))
        fc = im.sampleRegions(collection=pts, scale=20, tileScale=4, geometries=False)
        props = {"date": img.date().format("YYYY-MM-dd"), "unit": img.get("SPACECRAFT_NAME"),
                 "sza": img.get("MEAN_SOLAR_ZENITH_ANGLE"), "saa": img.get("MEAN_SOLAR_AZIMUTH_ANGLE"),
                 "vza12": img.get("MEAN_INCIDENCE_ZENITH_ANGLE_B12"), "tile": img.get("MGRS_TILE")}
        return fc.map(lambda f: f.set(props))

    table = base.map(per_scene).flatten()
    name = f"jazan_scene_points_{args.scenes_start}_{args.scenes_end}".replace("-", "")
    sel = ["pid", "stratum", "ndvi_mean", "elev", "slope", "aspect", "date", "unit", "sza", "saa", "vza12", "tile",
           "B4", "B8", "B12", "ndvi", "str", "cs_cdf"]
    task = ee.batch.Export.table.toDrive(collection=table, description=name, folder=args.drive_folder,
                                         fileNamePrefix=name, fileFormat="CSV", selectors=sel)
    task.start(); print("Started", name, task.id)
    return {"tasks": {name: task.id}, "points": len(gj["features"]), "period": [args.scenes_start, args.scenes_end],
            "note": "all scenes, unmasked; filter on cs_cdf offline"}


def stage_era5(args, aoi):
    months = S01.month_list(args.start, args.end)
    names = [f"m{y}_{m:02d}" for y, m in months]
    empty1 = ee.Image.constant(0).toFloat().updateMask(ee.Image(0))
    col = ee.ImageCollection(ERA5_ID)
    tasks = {}
    for band, short in [("volumetric_soil_water_layer_1", "era5_swvl1"), ("dewpoint_temperature_2m", "era5_d2m"),
                        ("temperature_2m", "era5_t2m")]:
        imgs = []
        for y, m in months:
            s = ee.Date.fromYMD(y, m, 1)
            c = col.filterDate(s, s.advance(1, "month")).select(band)
            imgs.append(ee.Image(ee.Algorithms.If(c.size().gt(0), c.first().toFloat(), empty1)).resample("bilinear"))
        name = f"jazan_{short}_monthly_{args.start}_{args.end}".replace("-", "")
        tasks[name] = S01.export_image(S01.stack(imgs, names), name, args.drive_folder)
        print("Started", name, tasks[name])
    return {"tasks": tasks, "collection": ERA5_ID}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "seasonal", "scenes", "era5"])
    p.add_argument("--project", required=True)
    p.add_argument("--aoi", default="jazan_aoi.geojson")
    p.add_argument("--start", default="2019-01"); p.add_argument("--end", default="2026-11")
    p.add_argument("--edges", default="optram_edges_seasonal.json")
    p.add_argument("--points", default="jazan_scene_points.geojson")
    p.add_argument("--scenes-start", default="2023-01-01"); p.add_argument("--scenes-end", default="2026-01-01")
    p.add_argument("--drive-folder", default="jazan_optram_gee")
    args = p.parse_args()
    ee.Initialize(project=args.project)
    aoi = S01.load_aoi(args.aoi)
    run = {"probe": stage_probe, "seasonal": stage_seasonal, "scenes": stage_scenes, "era5": stage_era5}[args.stage](args, aoi)
    prov = {"stage": args.stage, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "earthengine_api_version": ee.__version__, "project": args.project,
            "collections": {"sentinel2": S01.S2_ID, "cloud_score_plus": S01.CSP_ID, "era5_land": ERA5_ID},
            "grid": {"crs": S01.GRID_CRS, "crsTransform": S01.GRID_TRANSFORM}, **run}
    out = Path(f"provenance_rev_{args.stage}_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
    out.write_text(json.dumps(prov, indent=2, default=str)); print("Provenance written to", out)


if __name__ == "__main__":
    main()
