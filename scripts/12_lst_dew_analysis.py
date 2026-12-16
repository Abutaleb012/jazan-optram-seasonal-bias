"""Surface temperature and dew checks of the winter OPTRAM excess (Paper 1, uses the script 11 exports).

Physical basis. Evaporation uses energy, so a wetter surface stays cooler relative to the air.
dT = LST minus 2 m air temperature (ERA5-Land, at the overpass hour) is the thermal wetness signal.

Thermal wetness. A thermal trapezoid is fitted once, in May-June (the reference season of the winter
excess): hot (dry) and cool (wet) edges as the 95th and 5th dT percentiles in 0.02 NDVI bins of the
low-slope cells, as in TOTRAM and TVDI. Like the pooled OPTRAM trapezoid, the edges are then held
fixed. Because a dry surface heats less under the weaker winter sun, the edges are scaled each month
by k = available energy relative to May-June:

    WT = (k * dT_dry(NDVI) - dT) / (k * (dT_dry(NDVI) - dT_wet(NDVI))),  clipped to 0-1,

with k from ERA5-Land downward solar radiation at overpass (primary) or from the median dT of bare
low-slope cells (sensitivity). A cell that greens in winter moves along the NDVI axis, which the
edges already account for; only cooling beyond that raises WT. Edges re-fitted every month are also
computed but cannot detect wetting that is tied to NDVI (the edges move with the vegetated cells,
as a synthetic test showed), so they are reported for reference only.

Decision rules, fixed before the results were seen:
  R1  For vegetated cells (record-mean NDVI 0.30 or more, low-slope), the thermal record supports a
      real winter wetting if the WT change (Dec-Jan minus May-Jun) is at least half the OPTRAM change.
  R2  As for Sentinel-1: the winter change is consistent with water if it is at least half the
      August change (Aug minus May-Jun) of the same record. Evaluated only where the August change
      is positive.
  S   Sensitivity: the thermal record must register known moisture. Its regional monthly anomalies
      should correlate positively (WT) with SMAP L4 surface soil moisture anomalies. If they do not,
      a null winter result carries little weight.

Post hoc cooling index (added after the results above were seen, and reported as such). The
energy-scaled trapezoid saturated at 0 or 1 for many classes and failed check S, so a simpler
measure without fitted edges is also reported: for each month the median dT of bare low-slope cells
(NDVI below 0.10) is the same-scene energy reference, and

    cooling index  CI = 1 - dT / dT_bare,   0 = as warm as bare ground, 1 = at air temperature.

Its Dec-Jan and August changes from May-June are compared by NDVI class, year by year, and its
year-to-year August response is correlated with that of SMAP L4 (sensitivity). CI is not corrected
for the winter rise in NDVI, so any winter increase is an upper bound on cooling from water.

Dew. ERA5-Land hourly: fraction of pre-dawn hours (02-05 local) with skin temperature at or below
the 2 m dew point, and the same fraction at the Sentinel-2 overpass hour (~10:00 local).

Usage:
  python 12_lst_dew_analysis.py --gee <base exports> --new <script 11 exports> --src <static dir> --out <dir>
"""
import argparse, importlib.util, json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--gee", required=True, help="base exports (jazan_optram_monthly_*, ndvi, validfrac, smap)")
ap.add_argument("--new", required=True, help="script 11 exports")
ap.add_argument("--src", required=True, help="folder with elevation.tif and slope.tif")
ap.add_argument("--out", required=True)
ap.add_argument("--min-years", type=int, default=3, help="years needed per calendar month in a cell climatology")
ap.add_argument("--bin", type=float, default=0.02); ap.add_argument("--min-bin", type=int, default=60)
ap.add_argument("--pct", type=float, nargs=2, default=[95, 5], help="dry (hot) and wet (cool) edge percentiles")
a = ap.parse_args()
G_DIR, N_DIR, S_DIR, OUT = Path(a.gee), Path(a.new), Path(a.src), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = {"decision_rules": {"R1": "vegetated WT change >= 0.5 x OPTRAM change", "R2": "WT winter change >= 0.5 x WT August change",
                          "S": "regional WT anomalies correlate positively with SMAP anomalies"}}


def rd(p):
    with rasterio.open(p) as s:
        x = s.read(1).astype("float32")
        if s.nodata is not None: x[x == s.nodata] = np.nan
        return x, s.profile


def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)


# ------------------------------------------------------------------ base inputs (as in scripts 08 and 10)
W, months, prof = DYN.read_stack(str(G_DIR / "jazan_optram_monthly_*.tif"))
T, H, Wd = W.shape
V, vm, _ = DYN.read_stack(str(G_DIR / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months)
valid = V >= 0.5
W[~valid] = np.nan
N, nm, _ = DYN.read_stack(str(G_DIR / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months)
S, sm, _ = DYN.read_stack(str(G_DIR / "jazan_smap_sm_surface_monthly_*.tif")); S = DYN.align(S, sm, months)
el, _ = rd(S_DIR / "elevation.tif"); sl, _ = rd(S_DIR / "slope.tif")
inside = np.isfinite(el); pix = np.flatnonzero(inside.ravel())
flat = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, Gx, Sx = flat(W), flat(N), flat(S)
Gx_opt = np.where(np.isfinite(X), Gx, np.nan)
elv, slv = el.ravel()[pix], sl.ravel()[pix]
mon = np.array([m for _, m in months])
low = slv <= 8
C = DYN.climatology(X, mon); Nm = np.nanmean(DYN.climatology(Gx_opt, mon), 0)
terr = np.select([(elv < 100) & (slv < 2), (elv >= 100) & (elv < 400) & (slv < 4), (elv >= 400) & (elv < 1000), elv >= 1000],
                 ["Coastal plain", "Inland plain", "Foothills", "Mountains"], "Other")
NCL = [(-1, 0.10, "bare (< 0.10)"), (0.10, 0.15, "0.10 to 0.15"), (0.15, 0.30, "0.15 to 0.30"), (0.30, 0.50, "0.30 to 0.50"), (0.50, 2, "above 0.50")]
VEG = low & (Nm >= 0.30)


def dj_mj_aug(Cm):
    mj = np.nanmean(Cm[[4, 5]], 0)
    return np.nanmean(Cm[[11, 0]], 0) - mj, Cm[7] - mj


ex_w, ex_a = dj_mj_aug(C)


def read_vars(prefix, variables):
    """Yearly multi-variable exports with bands '<var>_mYYYY_MM' -> {var: (T, cells)} aligned to `months`."""
    files = sorted(N_DIR.glob(f"{prefix}_*.tif"))
    if not files: return None
    out = {v: np.full((T, H, Wd), np.nan, "float32") for v in variables}
    idx = {m: k for k, m in enumerate(months)}
    for f in files:
        with rasterio.open(f) as s:
            arr = s.read().astype("float32"); arr[arr <= -9990] = np.nan
            for b, d in enumerate(s.descriptions):
                mt = re.match(r"(\w+?)_m(\d{4})_(\d{2})$", d or "")
                if mt and mt.group(1) in out and (int(mt.group(2)), int(mt.group(3))) in idx:
                    out[mt.group(1)][idx[(int(mt.group(2)), int(mt.group(3)))]] = arr[b]
    return {v: flat(c) for v, c in out.items()}


def fit_edges(x, y):
    """Thermal trapezoid edges for one month: hot (dry) and cool (wet) dT percentiles per NDVI bin, OLS lines."""
    ok = np.isfinite(x) & np.isfinite(y) & (x > -0.05) & (x < 0.85)
    x, y = x[ok], y[ok]
    edges = np.arange(-0.05, 0.85 + 1e-9, a.bin)
    cen, hot, cool = [], [], []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        sel = (x >= lo_) & (x < hi_)
        if sel.sum() >= a.min_bin:
            cen.append((lo_ + hi_) / 2); hot.append(np.percentile(y[sel], a.pct[0])); cool.append(np.percentile(y[sel], a.pct[1]))
    if len(cen) < 5: return None
    bd, ad = np.polyfit(cen, hot, 1); bw, aw = np.polyfit(cen, cool, 1)
    return dict(dry_intercept=float(ad), dry_slope=float(bd), wet_intercept=float(aw), wet_slope=float(bw),
                n_bins=len(cen), ndvi_range=[round(cen[0], 3), round(cen[-1], 3)])


def anomaly_r(a1, a2, mon_, drop_winter=False):
    def anom(s):
        out = s.copy()
        for m in range(1, 13):
            k = mon_ == m
            out[k] = s[k] - np.nanmean(s[k])
        return out
    x1, x2 = anom(a1), anom(a2)
    k = np.isfinite(x1) & np.isfinite(x2)
    if drop_winter: k &= ~np.isin(mon_, [12, 1, 2])
    return (r3(pearsonr(x1[k], x2[k])[0]), int(k.sum())) if k.sum() > 10 else (None, int(k.sum()))


def wt_scaled(dt, nd, e, k):
    dry = e["dry_intercept"] + e["dry_slope"] * nd; wet = e["wet_intercept"] + e["wet_slope"] * nd
    den = k * (dry - wet)
    return np.where(den > 0.5, np.clip((k * dry - dt) / den, 0, 1), np.nan)


def analyse_thermal(prefix, label):
    D = read_vars(prefix, ("dT", "lst", "rs", "n"))
    if D is None:
        print("No", prefix, "files; skipped"); return None
    dT, RS = D["dT"], D["rs"]
    R = {"files_prefix": prefix}
    R["valid_cell_months_low_slope"] = int(np.isfinite(dT[:, low]).sum())
    R["valid_fraction_by_calendar_month_low_slope"] = {m: r3(np.mean(np.isfinite(dT[mon == m][:, low]))) for m in range(1, 13)}
    Cdt = DYN.climatology(dT, mon, min_years=a.min_years)
    CN = DYN.climatology(Gx, mon, min_years=a.min_years)
    Crs = DYN.climatology(RS, mon, min_years=a.min_years)
    bare = low & (Nm < 0.10)
    reg = lambda A, msk: np.array([np.nanmedian(A[k][msk]) if np.isfinite(A[k][msk]).sum() >= 200 else np.nan for k in range(A.shape[0])])
    rs_cl, dtb_cl = reg(Crs, low), reg(Cdt, bare)
    k_rad = rs_cl / np.nanmean(rs_cl[[4, 5]]); k_bare = dtb_cl / np.nanmean(dtb_cl[[4, 5]])
    R["energy_scale_k"] = {"solar_radiation": [r3(v) for v in k_rad], "bare_dT": [r3(v) for v in k_bare],
                           "solar_radiation_W_m2_by_month": [r3(v) for v in rs_cl], "bare_dT_K_by_month": [r3(v) for v in dtb_cl]}
    # fixed May-June trapezoid
    x_ref, y_ref = np.nanmean(CN[[4, 5]], 0), np.nanmean(Cdt[[4, 5]], 0)
    e_ref = fit_edges(np.where(low, x_ref, np.nan), np.where(low, y_ref, np.nan))
    R["thermal_edges_may_june"] = e_ref
    save = a.pct; a.pct = [98, 2]
    e_alt = fit_edges(np.where(low, x_ref, np.nan), np.where(low, y_ref, np.nan)); a.pct = save
    variants = {}
    for vname, e, kk in [("rad", e_ref, k_rad), ("bare", e_ref, k_bare), ("rad_edges_98_2", e_alt, k_rad)]:
        CW = np.stack([wt_scaled(Cdt[m], CN[m], e, kk[m]) for m in range(12)])
        variants[vname] = CW
    # re-fitted monthly edges (reference only)
    CWm = np.full_like(Cdt, np.nan)
    for m in range(12):
        e = fit_edges(np.where(low, CN[m], np.nan), np.where(low, Cdt[m], np.nan))
        if e: CWm[m] = wt_scaled(Cdt[m], CN[m], e, 1.0)
    variants["monthly_edges_reference_only"] = CWm
    wt_w, wt_a = dj_mj_aug(variants["rad"])
    dt_w, dt_a = dj_mj_aug(Cdt)
    rel = Cdt - dtb_cl[:, None]
    rel_w, rel_a = dj_mj_aug(rel)
    rows = []
    for dom, dm in [("low-slope", low), ("all terrain", np.ones_like(low))]:
        for tc in ["Coastal plain", "Inland plain", "Foothills", "Mountains", "All"]:
            tm = (terr == tc) if tc != "All" else np.ones_like(low)
            for lo_, hi_, lab in NCL:
                m = dm & tm & (Nm >= lo_) & (Nm < hi_) & np.isfinite(wt_w) & np.isfinite(ex_w)
                if m.sum() < 30: continue
                med = lambda v: r3(np.nanmedian(v[m]))
                row = dict(sensor=label, domain=dom, terrain=tc, ndvi=lab, n=int(m.sum()),
                           optram_dj_minus_mj=med(ex_w), optram_aug_minus_mj=med(ex_a),
                           wt_dj_minus_mj=med(wt_w), wt_aug_minus_mj=med(wt_a),
                           dT_dj_minus_mj_K=med(dt_w), dT_aug_minus_mj_K=med(dt_a),
                           dT_rel_bare_dj_minus_mj_K=med(rel_w), dT_rel_bare_aug_minus_mj_K=med(rel_a))
                for vname in ("bare", "rad_edges_98_2", "monthly_edges_reference_only"):
                    vw, va = dj_mj_aug(variants[vname]); row[f"wt_{vname}_dj_minus_mj"] = med(vw); row[f"wt_{vname}_aug_minus_mj"] = med(va)
                rows.append(row)
    tab = pd.DataFrame(rows); tab.to_csv(OUT / f"{label}_vs_optram_by_terrain_ndvi.csv", index=False)
    R["by_ndvi_low_slope"] = tab[(tab.domain == "low-slope") & (tab.terrain == "All")].to_dict("records")
    # decision rules on vegetated low-slope cells, primary variant and sensitivities
    m = VEG & np.isfinite(wt_w) & np.isfinite(ex_w)
    o_w = float(np.median(ex_w[m]))
    R["vegetated"] = {"n": int(m.sum()), "optram_dj_minus_mj": r3(o_w)}
    for vname, CW in variants.items():
        vw, va = dj_mj_aug(CW); t_w, t_a = float(np.nanmedian(vw[m])), float(np.nanmedian(va[m]))
        R["vegetated"][vname] = dict(wt_dj_minus_mj=r3(t_w), wt_aug_minus_mj=r3(t_a), wt_over_optram=r3(t_w / o_w) if o_w > 0 else None,
                                     R1_supports_water=bool(t_w >= 0.5 * o_w), R2_supports_water=None if t_a <= 0.02 else bool(t_w >= 0.5 * t_a))
    R["R1_supports_water"] = R["vegetated"]["rad"]["R1_supports_water"]
    R["R2_supports_water"] = R["vegetated"]["rad"]["R2_supports_water"]
    ok = m & np.isfinite(dt_w)
    R["cell_corr_vegetated"] = dict(n=int(m.sum()), r_optram_excess_vs_wt_excess=r3(pearsonr(ex_w[m], wt_w[m])[0]) if m.sum() > 10 else None,
                                    r_optram_excess_vs_dT_change=r3(pearsonr(ex_w[ok], dt_w[ok])[0]) if ok.sum() > 10 else None)
    # sensitivity S: monthly WT with the May-June edges and each month's own energy scale
    rs_reg = reg(RS, low); k_month = rs_reg / np.nanmean(rs_cl[[4, 5]])
    WTm = np.stack([wt_scaled(dT[k], Gx[k], e_ref, k_month[k]) if np.isfinite(k_month[k]) else np.full(dT.shape[1], np.nan) for k in range(T)])
    wt_reg, op_reg, sm_reg, dt_reg = reg(WTm, low), reg(X, low), reg(Sx, low), reg(dT, low)
    R["regional_anomaly_r"] = {
        "WT_vs_SMAP": anomaly_r(wt_reg, sm_reg, mon), "WT_vs_SMAP_without_DecFeb": anomaly_r(wt_reg, sm_reg, mon, True),
        "dT_vs_SMAP": anomaly_r(dt_reg, sm_reg, mon), "WT_vs_OPTRAM": anomaly_r(wt_reg, op_reg, mon),
        "WT_vs_OPTRAM_without_DecFeb": anomaly_r(wt_reg, op_reg, mon, True)}
    r_s = R["regional_anomaly_r"]["WT_vs_SMAP"][0]
    R["S_thermal_sees_moisture"] = None if r_s is None else bool(r_s > 0)
    # seasonal cycles for the figure (low-slope, by NDVI class)
    cyc = lambda A: {lab: [r3(np.nanmedian(A[k][low & (Nm >= lo_) & (Nm < hi_)])) for k in range(12)] for lo_, hi_, lab in NCL}
    R["cycle_wt_by_ndvi"], R["cycle_dT_by_ndvi_K"], R["cycle_optram_by_ndvi"] = cyc(variants["rad"]), cyc(Cdt), cyc(C)
    def to_map(v):
        o = np.full(H * Wd, np.nan, "float32"); o[pix] = v; return o.reshape(H, Wd)
    DYN.write(OUT / f"{label}_thermal_wetness_winter_excess.tif", to_map(np.where(low, wt_w, np.nan)), prof)
    DYN.write(OUT / f"{label}_dT_winter_change.tif", to_map(np.where(low, dt_w, np.nan)), prof)
    return R


def cooling_index(prefix, label):
    D = read_vars(prefix, ("dT",))
    if D is None: return None
    dT = D["dT"]; yrs = np.array([y for y, _ in months])
    bare = low & (Nm < 0.10)
    bmed = np.array([np.nanmedian(dT[k][bare]) for k in range(T)])
    CI = 1 - dT / bmed[:, None]
    def g(series, y, m):
        k = (yrs == y) & (mon == m)
        return float(series[k][0]) if k.any() else np.nan
    def per_year(series):
        out = []
        for y in range(2019, 2026):
            mj = np.nanmean([g(series, y, 5), g(series, y, 6)])
            out.append(dict(year=y, dj_minus_mj=r3(np.nanmean([g(series, y, 12), g(series, y + 1, 1)]) - mj), aug_minus_mj=r3(g(series, y, 8) - mj)))
        return out
    sm_reg = np.array([np.nanmedian(Sx[k][low]) for k in range(T)])
    op_reg = np.array([np.nanmedian(X[k][low]) for k in range(T)])
    R = {"bare_reference_dT_K": [r3(v) for v in bmed], "smap_per_year": per_year(sm_reg), "optram_per_year_low_slope": per_year(op_reg), "classes": {}}
    for lo_, hi_, lab in NCL[1:]:
        m = low & (Nm >= lo_) & (Nm < hi_)
        ser = np.array([np.nanmedian(CI[k][m]) for k in range(T)])
        clim = np.array([np.nanmean(ser[mon == mm]) for mm in range(1, 13)])
        dj, mj, au = np.mean(clim[[11, 0]]), np.mean(clim[[4, 5]]), clim[7]
        py = per_year(ser)
        aug_ci = np.array([d["aug_minus_mj"] for d in py], float); aug_sm = np.array([d["aug_minus_mj"] for d in R["smap_per_year"]], float)
        ok = np.isfinite(aug_ci) & np.isfinite(aug_sm)
        R["classes"][lab] = dict(n=int(m.sum()), cycle=[r3(v) for v in clim], dj_minus_mj=r3(dj - mj), aug_minus_mj=r3(au - mj),
                                 winter_over_aug=r3((dj - mj) / (au - mj)) if au - mj > 0.02 else None,
                                 winters_positive=int(sum(1 for d in py if d["dj_minus_mj"] is not None and d["dj_minus_mj"] > 0)),
                                 per_year=py, r_aug_response_vs_smap_across_years=r3(pearsonr(aug_ci[ok], aug_sm[ok])[0]) if ok.sum() >= 5 else None)
    return R


RES["optram_vegetated_reference"] = dict(n=int(VEG.sum()), optram_dj_minus_mj=r3(np.nanmedian(ex_w[VEG])), optram_aug_minus_mj=r3(np.nanmedian(ex_a[VEG])))
RES["landsat"] = analyse_thermal("jazan_landsat_lst_monthly", "landsat")
RES["cooling_index_post_hoc"] = {lab: cooling_index(pre, lab) for pre, lab in
                                  [("jazan_landsat_lst_monthly", "landsat"), ("jazan_modis_aqua_lst_monthly", "modis_aqua"), ("jazan_modis_terra_lst_monthly", "modis_terra")]}
for sensor in ("aqua", "terra"):
    r_ = analyse_thermal(f"jazan_modis_{sensor}_lst_monthly", f"modis_{sensor}")
    if r_: RES[f"modis_{sensor}"] = r_

# ------------------------------------------------------------------ dew
Dw = read_vars("jazan_era5_dew_monthly", ("dewpd", "gappd", "dewov"))
if Dw:
    R = {}
    for v in ("dewpd", "gappd", "dewov"):
        Cv = DYN.climatology(Dw[v], mon)
        for dom, dm in [("low_slope", low), ("coastal_plain", low & (terr == "Coastal plain")), ("vegetated", VEG)]:
            R[f"{v}_{dom}_by_month"] = [r3(np.nanmedian(Cv[k][dm])) for k in range(12)]
    pick = lambda arr, ks: r3(np.nanmean([arr[k] for k in ks]))
    for dom in ("low_slope", "coastal_plain", "vegetated"):
        R[f"summary_{dom}"] = {per: dict(predawn_dew_fraction=pick(R[f"dewpd_{dom}_by_month"], ks),
                                         overpass_dew_fraction=pick(R[f"dewov_{dom}_by_month"], ks),
                                         predawn_dewpoint_excess_K=pick(R[f"gappd_{dom}_by_month"], ks))
                               for per, ks in [("Dec-Jan", [11, 0]), ("May-Jun", [4, 5]), ("Aug", [7])]}
    RES["dew"] = R

json.dump(RES, open(OUT / "lst_dew_results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: RES[k] for k in RES if k in ("optram_vegetated_reference",)}, indent=1))
for k in ("landsat", "modis_aqua", "modis_terra"):
    if RES.get(k):
        R = RES[k]
        print(f"\n{k}: vegetated n={R['vegetated']['n']} OPTRAM DJ-MJ={R['vegetated']['optram_dj_minus_mj']}")
        for vn, vv in R["vegetated"].items():
            if isinstance(vv, dict): print(f"   WT[{vn}]", vv)
        print("  R1 supports water:", R["R1_supports_water"], " R2:", R["R2_supports_water"], " S thermal sees moisture:", R["S_thermal_sees_moisture"],
              " anomaly r:", R["regional_anomaly_r"])
        print(pd.DataFrame(R["by_ndvi_low_slope"])[["ndvi", "n", "optram_dj_minus_mj", "wt_dj_minus_mj", "wt_aug_minus_mj", "dT_dj_minus_mj_K", "dT_rel_bare_dj_minus_mj_K"]].to_string(index=False))
for lab, R in RES["cooling_index_post_hoc"].items():
    if not R: continue
    print(f"\ncooling index (post hoc), {lab}")
    for c, v in R["classes"].items():
        print(f"  {c:14s} n={v['n']:6d} DJ-MJ={v['dj_minus_mj']:+.3f} Aug-MJ={v['aug_minus_mj']:+.3f} winter/Aug={v['winter_over_aug']} winters>0: {v['winters_positive']}/7  r(Aug response, SMAP) across years={v['r_aug_response_vs_smap_across_years']}")
if RES.get("dew"):
    print("\ndew summary (low-slope):", RES["dew"]["summary_low_slope"])
print("Results written to", OUT)
