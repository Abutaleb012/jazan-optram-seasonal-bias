"""Thermal and dew exports for Paper 1: is the winter OPTRAM excess seen in surface temperature?

A wet surface stays cooler than the air because evaporation uses energy. If the December to
January OPTRAM excess over vegetation were added surface water, vegetated cells should cool
relative to the air in winter. This script exports the data for that test (analysed by
script 12) and the ERA5-Land dew data that close the dew question.

Stages:
  probe    scene counts and dates for Landsat 8/9, MODIS and ERA5-Land hourly (tiny getInfo calls)
  landsat  Landsat 8 and 9 Collection 2 Level-2 surface temperature (ST_B10, ~10:30 local).
           For every clear scene, dT = LST minus ERA5-Land 2 m air temperature at the nearest
           hour, and rs = ERA5-Land downward solar radiation in that hour (W m-2), used to scale
           for the energy available at overpass. Monthly medians of dT, LST and rs, and the number
           of clear scenes, averaged from 30 m into the 250 m grid (a cell is kept when at least
           half of it is clear).
  modis    MODIS Aqua (MYD11A2, 8-day, ~13:30 local) or Terra (MOD11A2, ~10:30 local) daytime
           LST at 1 km, dT against ERA5-Land air temperature at the overpass hours averaged
           over the same 8 days, and rs for the same hours; monthly medians on the 250 m grid
           (nearest neighbour).
  dew      ERA5-Land hourly: fraction of pre-dawn hours (02-05 local) with skin temperature at
           or below the 2 m dew point, the mean pre-dawn dew-point excess (d2m minus skin
           temperature), and the same fraction at the Sentinel-2 overpass hour (~10:00 local).

Usage (from the optram_monthly folder, venv active):
  python 11_gee_lst_dew.py probe   --project urban-heat-island-jazan
  python 11_gee_lst_dew.py landsat --project urban-heat-island-jazan
  python 11_gee_lst_dew.py modis   --project urban-heat-island-jazan --modis aqua
  python 11_gee_lst_dew.py dew     --project urban-heat-island-jazan
Each stage writes a provenance JSON. Exports go to the Drive folder jazan_optram_gee, one
GeoTIFF per year, on the same 250 m grid as every other product.
"""
import argparse, datetime as dt, importlib.util, json
from pathlib import Path
import ee

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s01", HERE / "01_gee_monthly_optram.py")
S01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S01)

L8_ID, L9_ID = "LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"
MODIS_ID = {"aqua": "MODIS/061/MYD11A2", "terra": "MODIS/061/MOD11A2"}
# overpass hours in UTC: local solar time is about UTC + 2.85 h at 42.7 E
MODIS_HOURS = {"aqua": (10, 11), "terra": (7, 8)}
E5H_ID = "ECMWF/ERA5_LAND/HOURLY"
RS_BAND = "surface_solar_radiation_downwards_hourly"   # J m-2 over the hour ending at the image time
ST_SCALE, ST_OFFSET = 0.00341802, 149.0          # Collection 2 ST_B10 to kelvin
ST_QA_MAX_K = 3.0                                 # drop pixels whose ST uncertainty exceeds 3 K
LANDSAT_SCALE = 30
PREDAWN_UTC = (23, 2)                             # 02:00-05:59 local (calendarRange wraps midnight)
OVERPASS_UTC = (7, 7)                             # 10:00-10:59 local, the Sentinel-2 overpass hour


def masked_const(names):
    return ee.Image.constant([0] * len(names)).rename(names).toFloat().updateMask(ee.Image(0))


def filled(img):
    """ERA5-Land is land-only: fill coastal gaps from the mean of valid neighbours."""
    return img.unmask(img.focalMean(2, "square", "pixels"))


def per_month_cat(images, ym, variables):
    """One image per month with the same bands -> one stack; bands named '<var>_mYYYY_MM'."""
    return ee.Image.cat([im.rename([f"{v}_m{yy}_{mm:02d}" for v in variables]) for im, (yy, mm) in zip(images, ym)])


def era5_nearest_hour(date, band):
    d = ee.Date(date)
    c = ee.ImageCollection(E5H_ID).filterDate(d.advance(-30, "minute"), d.advance(30, "minute")).select(band)
    return ee.Image(ee.Algorithms.If(c.size().gt(0), filled(c.first()), masked_const([band])))


# --------------------------------------------------------------------------- Landsat
def landsat_collection(aoi):
    return ee.ImageCollection(L8_ID).merge(ee.ImageCollection(L9_ID)).filterBounds(aoi)


def landsat_scene(img):
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(0b11111).eq(0).And(qa.bitwiseAnd(1 << 7).eq(0))   # fill, dilated cloud, cirrus, cloud, shadow; water
    lst = img.select("ST_B10").multiply(ST_SCALE).add(ST_OFFSET)
    ok = clear.And(img.select("ST_QA").multiply(0.01).lte(ST_QA_MAX_K)).And(lst.gt(250))
    tair = era5_nearest_hour(img.date(), "temperature_2m").resample("bilinear")
    rs = era5_nearest_hour(img.date(), RS_BAND).divide(3600).resample("bilinear")
    out = lst.subtract(tair).rename("dT").addBands(lst.rename("lst")).addBands(rs.rename("rs"))
    return out.updateMask(ok).copyProperties(img, ["system:time_start"])


def landsat_month(base, y, m):
    s = ee.Date.fromYMD(y, m, 1)
    col = base.filterDate(s, s.advance(1, "month")).map(landsat_scene)
    comp = ee.Image(ee.Algorithms.If(
        col.size().gt(0),
        col.median().addBands(col.select("dT").count().rename("n")).toFloat(),
        masked_const(["dT", "lst", "rs", "n"])))
    comp = comp.setDefaultProjection(crs=S01.GRID_CRS, scale=LANDSAT_SCALE)
    vf = comp.select("dT").mask().rename("vf")
    g = comp.addBands(vf).reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
    return g.select(["dT", "lst", "rs", "n"]).updateMask(g.select("vf").gte(0.5))


def stage_landsat(args, aoi):
    base = landsat_collection(aoi)
    months = S01.month_list(args.start, args.end)
    tasks = {}
    for y in sorted({yy for yy, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]
        img = per_month_cat([landsat_month(base, yy, mm) for yy, mm in ym], ym, ("dT", "lst", "rs", "n"))
        name = f"jazan_landsat_lst_monthly_{y}"
        tasks[name] = S01.export_image(img, name, args.drive_folder)
        print("Started", name, tasks[name])
    return {"tasks": tasks, "collections": [L8_ID, L9_ID, E5H_ID],
            "params": {"qa_pixel_clear_bits": "0-4 and 7 all zero", "st_qa_max_k": ST_QA_MAX_K,
                       "st_scale_offset": [ST_SCALE, ST_OFFSET], "air_temperature": "ERA5-Land temperature_2m, nearest hour, bilinear, coastal gaps filled from neighbours",
                       "solar_radiation": "ERA5-Land surface_solar_radiation_downwards_hourly / 3600, nearest hour",
                       "composite": "monthly median of per-scene dT and LST", "to_grid": "mean of 30 m pixels, kept if valid fraction >= 0.5"}}


# --------------------------------------------------------------------------- MODIS
def modis_scene_fn(hours):
    def f(img):
        qc = img.select("QC_Day")
        mand, err = qc.bitwiseAnd(3), qc.rightShift(6).bitwiseAnd(3)
        ok = mand.eq(0).Or(mand.eq(1).And(err.lte(1)))            # good, or other quality with LST error <= 2 K
        lst = img.select("LST_Day_1km").multiply(0.02)
        s = img.date()
        c = (ee.ImageCollection(E5H_ID).filterDate(s, s.advance(8, "day"))
             .filter(ee.Filter.calendarRange(hours[0], hours[1], "hour")).select(["temperature_2m", RS_BAND]))
        cm = filled(c.mean())
        tair = cm.select("temperature_2m").resample("bilinear")
        rs = cm.select(RS_BAND).divide(3600).resample("bilinear")
        out = lst.subtract(tair).rename("dT").addBands(lst.rename("lst")).addBands(rs.rename("rs"))
        return out.updateMask(ok.And(lst.gt(250))).copyProperties(img, ["system:time_start"])
    return f


def stage_modis(args, aoi):
    sid, hours = MODIS_ID[args.modis], MODIS_HOURS[args.modis]
    base = ee.ImageCollection(sid).filterBounds(aoi).map(modis_scene_fn(hours))
    months = S01.month_list(args.start, args.end)
    tasks = {}
    for y in sorted({yy for yy, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]
        comps = []
        for yy, mm in ym:
            s = ee.Date.fromYMD(yy, mm, 1)
            col = base.filterDate(s, s.advance(1, "month"))
            comps.append(ee.Image(ee.Algorithms.If(col.size().gt(0),
                                                   col.median().addBands(col.select("dT").count().rename("n")).toFloat(),
                                                   masked_const(["dT", "lst", "rs", "n"]))))
        img = per_month_cat(comps, ym, ("dT", "lst", "rs", "n"))
        name = f"jazan_modis_{args.modis}_lst_monthly_{y}"
        tasks[name] = S01.export_image(img, name, args.drive_folder)
        print("Started", name, tasks[name])
    return {"tasks": tasks, "collections": [sid, E5H_ID],
            "params": {"qc": "mandatory QA good, or other quality with LST error <= 2 K", "air_hours_utc": hours,
                       "composite": "monthly median of 8-day dT and LST", "to_grid": "nearest neighbour from 1 km"}}


# --------------------------------------------------------------------------- dew
def dew_month(y, m):
    s = ee.Date.fromYMD(y, m, 1)
    hourly = ee.ImageCollection(E5H_ID).filterDate(s, s.advance(1, "month")).select(["skin_temperature", "dewpoint_temperature_2m"])

    def per_hour(i):
        skin, d2m = filled(i.select("skin_temperature")), filled(i.select("dewpoint_temperature_2m"))
        return skin.lte(d2m).rename("dew").addBands(d2m.subtract(skin).rename("gap")).toFloat()

    pre = hourly.filter(ee.Filter.calendarRange(PREDAWN_UTC[0], PREDAWN_UTC[1], "hour")).map(per_hour)
    ovp = hourly.filter(ee.Filter.calendarRange(OVERPASS_UTC[0], OVERPASS_UTC[1], "hour")).map(per_hour)
    empty = masked_const(["dew", "gap"])
    p = ee.Image(ee.Algorithms.If(pre.size().gt(0), pre.mean(), empty))
    o = ee.Image(ee.Algorithms.If(ovp.size().gt(0), ovp.mean(), empty))
    return p.select(["dew", "gap"]).addBands(o.select("dew").rename("dewov")).resample("bilinear")


def stage_dew(args, aoi):
    months = S01.month_list(args.start, args.end)
    tasks = {}
    for y in sorted({yy for yy, _ in months}):
        ym = [(yy, mm) for yy, mm in months if yy == y]
        img = per_month_cat([dew_month(yy, mm) for yy, mm in ym], ym, ("dewpd", "gappd", "dewov"))
        name = f"jazan_era5_dew_monthly_{y}"
        tasks[name] = S01.export_image(img, name, args.drive_folder)
        print("Started", name, tasks[name])
    return {"tasks": tasks, "collections": [E5H_ID],
            "params": {"predawn_utc_hours": PREDAWN_UTC, "overpass_utc_hours": OVERPASS_UTC,
                       "dewpd": "fraction of pre-dawn hours with skin temperature <= 2 m dew point",
                       "gappd": "mean pre-dawn (dew point minus skin temperature), K",
                       "dewov": "same fraction at the Sentinel-2 overpass hour"}}


# --------------------------------------------------------------------------- probe
def stage_probe(args, aoi):
    out = {}
    ls = landsat_collection(aoi)
    for y in (2019, 2022, 2025, 2026):
        c = ls.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        out[f"landsat_{y}"] = c.aggregate_histogram("SPACECRAFT_ID").getInfo()
        print(y, "Landsat scenes:", out[f"landsat_{y}"])
    first = ee.Image(ls.filterDate("2024-01-01", "2024-02-01").first())
    out["landsat_example"] = first.toDictionary(["LANDSAT_PRODUCT_ID", "SCENE_CENTER_TIME", "SUN_ELEVATION"]).getInfo()
    print("Example Landsat scene:", out["landsat_example"])
    for k, sid in MODIS_ID.items():
        c = ee.ImageCollection(sid).filterDate("2019-01-01", "2027-01-01")
        out[f"modis_{k}_latest"] = ee.Date(c.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()
        print("MODIS", k, "latest", out[f"modis_{k}_latest"])
    e5 = ee.ImageCollection(E5H_ID).filterDate("2026-10-01", "2027-01-01")
    out["era5_hourly_latest"] = ee.Date(e5.aggregate_max("system:time_start")).format("YYYY-MM-dd HH:mm").getInfo()
    out["era5_hourly_bands"] = ee.Image(e5.first()).bandNames().getInfo()
    print("ERA5-Land hourly latest", out["era5_hourly_latest"])
    need = {"temperature_2m", "skin_temperature", "dewpoint_temperature_2m", RS_BAND}
    print("ERA5-Land bands present:", need.issubset(set(out["era5_hourly_bands"])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["probe", "landsat", "modis", "dew"])
    p.add_argument("--project", required=True)
    p.add_argument("--aoi", default="jazan_aoi.geojson")
    p.add_argument("--start", default="2019-01"); p.add_argument("--end", default="2026-11")
    p.add_argument("--modis", choices=["aqua", "terra"], default="aqua")
    p.add_argument("--drive-folder", default="jazan_optram_gee")
    args = p.parse_args()
    ee.Initialize(project=args.project)
    aoi = S01.load_aoi(args.aoi)
    run = {"probe": stage_probe, "landsat": stage_landsat, "modis": stage_modis, "dew": stage_dew}[args.stage](args, aoi)
    prov = {"stage": args.stage, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "earthengine_api_version": ee.__version__, "project": args.project, "period": [args.start, args.end],
            "grid": {"crs": S01.GRID_CRS, "crsTransform": S01.GRID_TRANSFORM}, **run}
    out = Path(f"provenance_lst_{args.stage}_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
    out.write_text(json.dumps(prov, indent=2, default=str)); print("Provenance written to", out)


if __name__ == "__main__":
    main()
