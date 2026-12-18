"""Earth Engine runs for the second review round (Paper 1).

Stages:
  probe    checks that the collections and scene properties used below exist (tiny getInfo calls)
  sunnorm  monthly OPTRAM after normalising each scene's B4, B8 and B12 to a fixed solar zenith
           angle (30 degrees, nadir view) with the c-factor method and the HLS v2.0 global BRDF
           coefficients (Roy et al. 2016, 2017). Same grid, months, mask and pooled edges as script 01.
  monthdry variant 5 (month-specific dry edge, pooled wet-minus-dry range) computed exactly at 20 m
           before averaging to 250 m, replacing the approximate 250 m recomputation.
  points2  the 720 fixed points, every 2023-2025 scene: B4, B8, B8A, B11, B12 surface reflectance, B12 top-of-
           atmosphere reflectance from the matching Level-1C scene, and the solar and B12 view zenith and azimuth
           angles. Used for the canopy-water index (NDMI, B8A and B11), the L1C/L2A comparison by stratum and month,
           and a local BRDF fit.
  toa      B12 top-of-atmosphere (L1C) and surface reflectance (L2A) medians for Dec-Jan, Mar,
           May-Jun and Sep, 2023-2025, on the 250 m grid: is the winter darkening present before
           atmospheric correction?

Sentinel-1 by orbit: run script 05 again with --orbit DESCENDING (the existing exports are ascending).

Usage (from the optram_monthly folder, venv active):
  python 15_gee_second_round.py probe    --project urban-heat-island-jazan
  python 15_gee_second_round.py sunnorm  --project urban-heat-island-jazan
  python 15_gee_second_round.py monthdry --project urban-heat-island-jazan
  python 15_gee_second_round.py toa      --project urban-heat-island-jazan
  python 15_gee_second_round.py points2  --project urban-heat-island-jazan
Each stage writes a provenance JSON. Exports go to the Drive folder jazan_optram_gee.
"""
import argparse, datetime as dt, importlib.util, json, math
from pathlib import Path
import ee

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s01", HERE / "01_gee_monthly_optram.py")
S01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S01)

L1C_ID = "COPERNICUS/S2_HARMONIZED"
SZA_REF = 30.0
# HLS v2.0 User Guide, Table 4 (fiso, fgeo, fvol)
COEF = {"B4": (0.1690, 0.0227, 0.0574), "B8": (0.3093, 0.0330, 0.1535), "B12": (0.2658, 0.0387, 0.0639)}


def kernels_nadir(sza_deg):
    """Ross-Thick and Li-Sparse-Reciprocal kernels at nadir view (vza = 0), h/b = 2, b/r = 1.
    Works on Python floats and on ee.Number (same formulas)."""
    if isinstance(sza_deg, (int, float)):
        t = math.radians(sza_deg)
        kvol = ((math.pi / 2 - t) * math.cos(t) + math.sin(t)) / (math.cos(t) + 1) - math.pi / 4
        sec = 1 / math.cos(t) + 1
        ct = min(1.0, 2 * math.tan(t) / sec)
        tt = math.acos(ct)
        O = (tt - math.sin(tt) * math.cos(tt)) * sec / math.pi
        kgeo = O - sec + 0.5 * (1 + math.cos(t)) / math.cos(t)
        return kvol, kgeo
    t = ee.Number(sza_deg).multiply(math.pi / 180)
    c, s = t.cos(), t.sin()
    kvol = ee.Number(math.pi / 2).subtract(t).multiply(c).add(s).divide(c.add(1)).subtract(math.pi / 4)
    sec = ee.Number(1).divide(c).add(1)
    ct = t.tan().multiply(2).divide(sec).min(1)
    tt = ct.acos()
    O = tt.subtract(tt.sin().multiply(tt.cos())).multiply(sec).divide(math.pi)
    kgeo = O.subtract(sec).add(ee.Number(1).add(c).multiply(0.5).divide(c))
    return kvol, kgeo


def brdf_nadir(band, sza):
    fi, fg, fv = COEF[band]
    kv, kg = kernels_nadir(sza)
    if isinstance(sza, (int, float)):
        return fi + fv * kv + fg * kg
    return ee.Number(fi).add(kv.multiply(fv)).add(kg.multiply(fg))


def sunnorm_indices(img):
    """Cloud Score+ mask, then each band x c-factor = R(SZA_REF)/R(SZA_scene), then NDVI, STR, MNDWI."""
    img = img.updateMask(img.select(S01.CS_BAND).gte(S01.CS_THRESHOLD))
    sza = ee.Number(img.get("MEAN_SOLAR_ZENITH_ANGLE"))
    r = img.select(["B3", "B4", "B8", "B11", "B12"]).divide(10000)
    bands = {}
    for b in ("B4", "B8", "B12"):
        cf = ee.Number(brdf_nadir(b, SZA_REF)).divide(brdf_nadir(b, sza))
        bands[b] = r.select(b).multiply(cf)
    ndvi = bands["B8"].subtract(bands["B4"]).divide(bands["B8"].add(bands["B4"])).rename("ndvi")
    sw = bands["B12"]
    str_ = sw.multiply(-1).add(1).pow(2).divide(sw.multiply(2)).rename("str")
    mndwi = r.normalizedDifference(["B3", "B11"]).rename("mndwi")
    return ndvi.addBands(str_).addBands(mndwi).updateMask(sw.gt(0.001)).copyProperties(img, ["system:time_start"])


def monthly(base, fn, y, m):
    start = ee.Date.fromYMD(y, m, 1)
    col = base.filterDate(start, start.advance(1, "month")).map(fn)
    return ee.Image(ee.Algorithms.If(col.size().gt(0), col.median().toFloat(), S01.empty_indices()))


def stage_probe(args, aoi):
    s2 = S01.s2_collection(aoi).filterDate("2024-01-01", "2024-01-15")
    l1 = ee.ImageCollection(L1C_ID).filterBounds(aoi).filterDate("2024-01-01", "2024-01-15")
    out = {"l2a_scenes_jan2024_first_half": s2.size().getInfo(),
           "l1c_scenes_jan2024_first_half": l1.size().getInfo(),
           "sza_property_example": s2.first().get("MEAN_SOLAR_ZENITH_ANGLE").getInfo(),
           "cfactor_B12_sza44_to_30_server": ee.Number(brdf_nadir("B12", SZA_REF)).divide(brdf_nadir("B12", ee.Number(44))).getInfo(),
           "cfactor_B12_sza44_to_30_client": brdf_nadir("B12", SZA_REF) / brdf_nadir("B12", 44.0),
           "l2a_bands_after_l1c_link": s2.linkCollection(l1.map(lambda i: i.select(["B12"], ["B12_toa"]).copyProperties(i, ["system:index"])),
                                                         ["B12_toa"]).first().bandNames().getInfo()}
    print(json.dumps(out, indent=1))
    return out


def stage_sunnorm(args, aoi):
    """One export per block of --chunk months (default 3): whole-year stacks ran out of memory."""
    e = json.loads(Path(args.edges).read_text())["pooled"]
    base = S01.s2_collection(aoi); months = S01.month_list(args.start, args.end); tasks = {}
    if args.only:
        keep = set(args.only.split(","))
    for y in sorted({y for y, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y and (not args.months or mm in args.months)]
        for k in range(0, len(ym), args.chunk):
            part = ym[k:k + args.chunk]
            name = f"jazan_optram_sunnorm_{y}_m{part[0][1]:02d}-{part[-1][1]:02d}"
            if args.only and name not in keep:
                continue
            names = [f"m{yy}_{mm:02d}" for yy, mm in part]
            imgs = [S01.to_grid(S01.optram_from(monthly(base, sunnorm_indices, yy, mm), e)) for yy, mm in part]
            tasks[name] = S01.export_image(S01.stack(imgs, names), name, args.drive_folder); print("Started", name, tasks[name])
    return {"tasks": tasks, "sza_ref": SZA_REF, "brdf_coefficients": COEF, "edges_used": e, "months_per_task": args.chunk, "months": args.months}


def stage_monthdry(args, aoi):
    p = json.loads(Path(args.edges).read_text())["pooled"]
    bm = json.loads(Path(args.month_edges).read_text())
    rng = (p["wet_intercept"] - p["dry_intercept"], p["wet_slope"] - p["dry_slope"])    # pooled wet-minus-dry range
    base = S01.s2_collection(aoi); months = S01.month_list(args.start, args.end); tasks = {}
    for y in sorted({y for y, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]; names = [f"m{yy}_{mm:02d}" for yy, mm in ym]
        out = []
        for yy, mm in ym:
            c = S01.monthly_indices(base, yy, mm); d = bm[str(mm)]
            e = {"dry_intercept": d["dry_i"], "dry_slope": d["dry_s"],
                 "wet_intercept": d["dry_i"] + rng[0], "wet_slope": d["dry_s"] + rng[1]}
            out.append(S01.to_grid(S01.optram_from(c, e)))
        name = f"jazan_optram_monthdry_monthly_{y}"
        tasks[name] = S01.export_image(S01.stack(out, names), name, args.drive_folder); print("Started", name, tasks[name])
    return {"tasks": tasks, "month_edges": bm, "pooled_range": rng}


def stage_toa(args, aoi):
    csp = ee.ImageCollection(S01.CSP_ID)
    def b12(cid):
        def f(img):
            img = img.updateMask(img.select(S01.CS_BAND).gte(S01.CS_THRESHOLD))
            return img.select("B12").divide(10000).copyProperties(img, ["system:time_start"])
        return ee.ImageCollection(cid).filterBounds(aoi).filterDate("2023-01-01", "2026-01-01").linkCollection(csp, [S01.CS_BAND]).map(f)
    toa, sr = b12(L1C_ID), b12(S01.S2_ID)
    sets = {"DJ": (12, 1), "MAR": (3, 3), "MJ": (5, 6), "SEP": (9, 9)}
    bands = []
    for k, (m1, m2) in sets.items():
        flt = (ee.Filter.Or(ee.Filter.calendarRange(12, 12, "month"), ee.Filter.calendarRange(1, 1, "month"))
               if k == "DJ" else ee.Filter.calendarRange(m1, m2, "month"))
        bands += [S01.to_grid(toa.filter(flt).median()).rename(f"toa_{k}"), S01.to_grid(sr.filter(flt).median()).rename(f"sr_{k}")]
    img = ee.Image.cat(bands); name = "jazan_b12_toa_vs_sr_2023_2025"
    return {"tasks": {name: S01.export_image(img, name, args.drive_folder)}, "l1c": L1C_ID, "l2a": S01.S2_ID}


def stage_points2(args, aoi):
    gj = json.loads(Path(args.points).read_text())
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(f["geometry"]["coordinates"]), f["properties"]) for f in gj["features"]])
    toa = (ee.ImageCollection(L1C_ID).filterBounds(aoi).filterDate(args.scenes_start, args.scenes_end)
           .map(lambda i: i.select(["B12"], ["B12_toa"]).copyProperties(i, ["system:index"])))
    base = (S01.s2_collection(aoi).filterDate(args.scenes_start, args.scenes_end)
            .linkCollection(toa, ["B12_toa"]))       # matched on system:index (same granule)

    def per_scene(img):
        r = img.select(["B4", "B8", "B8A", "B11", "B12"]).divide(10000)
        t = ee.Image(ee.Algorithms.If(img.bandNames().contains("B12_toa"),
                                      img.select("B12_toa").divide(10000), ee.Image.constant(-1).rename("B12_toa")))
        im = r.addBands(t).addBands(img.select("cs_cdf"))
        fc = im.sampleRegions(collection=pts, scale=20, tileScale=4, geometries=False)
        props = {"date": img.date().format("YYYY-MM-dd"), "unit": img.get("SPACECRAFT_NAME"),
                 "sza": img.get("MEAN_SOLAR_ZENITH_ANGLE"), "saa": img.get("MEAN_SOLAR_AZIMUTH_ANGLE"),
                 "vza12": img.get("MEAN_INCIDENCE_ZENITH_ANGLE_B12"), "vaa12": img.get("MEAN_INCIDENCE_AZIMUTH_ANGLE_B12"),
                 "tile": img.get("MGRS_TILE")}
        return fc.map(lambda f: f.set(props))

    table = base.map(per_scene).flatten()
    name = f"jazan_scene_points2_{args.scenes_start}_{args.scenes_end}".replace("-", "")
    sel = ["pid", "stratum", "ndvi_mean", "date", "unit", "sza", "saa", "vza12", "vaa12", "tile",
           "B4", "B8", "B8A", "B11", "B12", "B12_toa", "cs_cdf"]
    task = ee.batch.Export.table.toDrive(collection=table, description=name, folder=args.drive_folder,
                                         fileNamePrefix=name, fileFormat="CSV", selectors=sel)
    task.start(); print("Started", name, task.id)
    return {"tasks": {name: task.id}, "points": len(gj["features"]), "period": [args.scenes_start, args.scenes_end],
            "l1c": L1C_ID, "join": "linkCollection on system:index", "note": "B12_toa = -1 where no L1C granule matched"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "sunnorm", "monthdry", "toa", "points2"])
    p.add_argument("--project", required=True)
    p.add_argument("--aoi", default="jazan_aoi.geojson")
    p.add_argument("--start", default="2019-01"); p.add_argument("--end", default="2026-11")
    p.add_argument("--edges", default="optram_edges_pooled.json")
    p.add_argument("--month-edges", default="optram_edges_by_month.json")
    p.add_argument("--drive-folder", default="jazan_optram_gee")
    p.add_argument("--points", default="jazan_scene_points.geojson")
    p.add_argument("--chunk", type=int, default=3, help="sunnorm: months per export task")
    p.add_argument("--only", default="", help="sunnorm: comma-separated task names to (re)start")
    p.add_argument("--months", type=lambda v: [int(x) for x in v.split(",")], default=None,
                   help="sunnorm: calendar months to export, e.g. 1,5,6,8,12")
    p.add_argument("--scenes-start", default="2023-01-01"); p.add_argument("--scenes-end", default="2026-01-01")
    a = p.parse_args()
    ee.Initialize(project=a.project)
    aoi = S01.load_aoi(a.aoi)
    run = {"probe": stage_probe, "sunnorm": stage_sunnorm, "monthdry": stage_monthdry, "toa": stage_toa, "points2": stage_points2}[a.stage](a, aoi)
    prov = {"script": Path(__file__).name, "stage": a.stage, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "ee_version": ee.__version__, "project": a.project, "period": [a.start, a.end],
            "collections": {"sentinel2_l2a": S01.S2_ID, "sentinel2_l1c": L1C_ID, "cloud_score_plus": S01.CSP_ID},
            "mask": {"band": S01.CS_BAND, "threshold": S01.CS_THRESHOLD},
            "grid": {"crs": S01.GRID_CRS, "crsTransform": S01.GRID_TRANSFORM}, "reducer": "median per month, mean 20 m to 250 m",
            **run}
    Path(f"provenance_secondround_{a.stage}.json").write_text(json.dumps(prov, indent=1, default=str))


if __name__ == "__main__":
    main()
