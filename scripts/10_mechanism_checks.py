"""Mechanism checks and exact correction for Paper 1, revision 1 (uses the 13-14 Dec 2026 exports).

A  Sentinel-1 (ascending, ~18:00 local): VV and VH change Dec-Jan minus May-Jun, and Aug minus May-Jun,
   by terrain class and record-mean NDVI class, beside the OPTRAM change for the same cells;
   bare cells by elevation; steep slopes by aspect.
B  Exact correction: headline products from the 20 m season-specific and non-winter-edge exports.
C  STR / NDVI split of the winter excess (climatological medians, low-slope terrain).
D  Clear-scene counts per cell-month (nclear) by calendar month and by year.
E  ERA5-Land top-layer soil water and 2 m temperature seasonal cycle on low-slope terrain.
F  Per-scene test at 720 fixed points: within-point regression of STR, B12 and NDVI on solar zenith
   angle in the dry months, by stratum; Sentinel-2 unit offsets in 2025.

Usage:
  python 10_mechanism_checks.py --gee <base exports> --new <new exports> --src <assessment dir> --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--gee", required=True); ap.add_argument("--new", required=True)
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--edges", default=str(HERE.parent / "params" / "optram_edges_seasonal.json"))
a = ap.parse_args()
G_DIR, N_DIR, S_DIR, OUT = Path(a.gee), Path(a.new), Path(a.src), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = {}


def rd(p):
    with rasterio.open(p) as s:
        x = s.read(1).astype("float32")
        if s.nodata is not None: x[x == s.nodata] = np.nan
        return x


def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)


def summ(v):
    v = v[np.isfinite(v)]
    if v.size == 0: return dict(n=0)
    return dict(n=int(v.size), median=r3(np.median(v)), q25=r3(np.percentile(v, 25)), q75=r3(np.percentile(v, 75)))


# ------------------------------------------------------------------ base inputs (as in script 08)
W, months, prof = DYN.read_stack(str(G_DIR / "jazan_optram_monthly_*.tif"))
T, H, Wd = W.shape
V, vm, _ = DYN.read_stack(str(G_DIR / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months)
valid = V >= 0.5
W[~valid] = np.nan
N, nm, _ = DYN.read_stack(str(G_DIR / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months); N[~np.isfinite(W)] = np.nan
S, sm, _ = DYN.read_stack(str(G_DIR / "jazan_smap_sm_surface_monthly_*.tif")); S = DYN.align(S, sm, months)
el = rd(S_DIR / "elevation.tif"); sl = rd(S_DIR / "slope.tif"); crop = rd(S_DIR / "worldcover_40_fraction.tif")
inside = np.isfinite(el); pix = np.flatnonzero(inside.ravel())
flat = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, Gx, Sx = flat(W), flat(N), flat(S)
elv, slv, crv = el.ravel()[pix], sl.ravel()[pix], np.nan_to_num(crop.ravel()[pix])
years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months])
low = slv <= 8
z = np.where(np.isfinite(el), el, np.nanmin(el)); drow, dcol = np.gradient(z, 250.0)
aspv = ((np.degrees(np.arctan2(-dcol, drow)) + 360) % 360).ravel()[pix]
asp_cls = np.select([(aspv >= 315) | (aspv < 45), aspv < 135, aspv < 225], ["N", "E", "S"], "W")
C = DYN.climatology(X, mon); CN = DYN.climatology(Gx, mon); Nm = np.nanmean(CN, 0)
terr = np.select([(elv < 100) & (slv < 2), (elv >= 100) & (elv < 400) & (slv < 4), (elv >= 400) & (elv < 1000), elv >= 1000],
                 ["Coastal plain", "Inland plain", "Foothills", "Mountains"], "Other")
NCL = [(-1, 0.10, "bare (< 0.10)"), (0.10, 0.15, "0.10 to 0.15"), (0.15, 0.30, "0.15 to 0.30"), (0.30, 0.50, "0.30 to 0.50"), (0.50, 2, "above 0.50")]


def dj_mj_aug(Cm):
    """Cm: 12 x cells climatology -> (Dec-Jan minus May-Jun, Aug minus May-Jun)."""
    mj = np.nanmean(Cm[[4, 5]], 0)
    return np.nanmean(Cm[[11, 0]], 0) - mj, Cm[7] - mj


ex_w, ex_a = dj_mj_aug(C)

# ------------------------------------------------------------------ A Sentinel-1
VV = np.full((12, pix.size), np.nan, "float32"); VH = VV.copy(); NS = {}
for m in range(1, 13):
    f = N_DIR / f"jazan_s1_ascending_month{m:02d}_2019_2026.tif"
    with rasterio.open(f) as s:
        b = s.read().astype("float32"); b[b <= -9990] = np.nan
    VV[m - 1] = b[0].ravel()[pix]; VH[m - 1] = b[1].ravel()[pix]; NS[m] = int(np.nanmax(b[2]))
RES["s1_scenes_per_calendar_month"] = NS
vv_w, vv_a = dj_mj_aug(VV); vh_w, vh_a = dj_mj_aug(VH)
rows = []
for dom, dm in [("low-slope", low), ("all terrain", np.ones_like(low))]:
    for tc in ["Coastal plain", "Inland plain", "Foothills", "Mountains", "All"]:
        tm = (terr == tc) if tc != "All" else np.ones_like(low)
        for lo, hi, lab in NCL:
            m = dm & tm & (Nm >= lo) & (Nm < hi) & np.isfinite(vv_w) & np.isfinite(ex_w)
            if m.sum() < 30: continue
            rows.append(dict(domain=dom, terrain=tc, ndvi=lab, n=int(m.sum()),
                             optram_dj_minus_mj=r3(np.median(ex_w[m])), optram_aug_minus_mj=r3(np.median(ex_a[m])),
                             vv_dj_minus_mj_db=r3(np.median(vv_w[m])), vv_aug_minus_mj_db=r3(np.median(vv_a[m])),
                             vh_dj_minus_mj_db=r3(np.median(vh_w[m])), vh_aug_minus_mj_db=r3(np.median(vh_a[m]))))
s1tab = pd.DataFrame(rows); s1tab.to_csv(OUT / "s1_vs_optram_by_terrain_ndvi.csv", index=False)
RES["s1_low_slope_all_terrain_classes"] = s1tab[(s1tab.domain == "low-slope") & (s1tab.terrain == "All")].to_dict("records")
# aspect on steep slopes, bare and vegetated
steep = slv > 12; arow = []
for ac in ["N", "E", "S", "W"]:
    for lab, nm_ in [("bare", (Nm < 0.10)), ("vegetated", (Nm >= 0.30))]:
        m = steep & (asp_cls == ac) & nm_ & np.isfinite(vv_w)
        arow.append(dict(aspect=ac, cover=lab, n=int(m.sum()), optram_dj_minus_mj=r3(np.median(ex_w[m])) if m.any() else None,
                         vv_dj_minus_mj_db=r3(np.median(vv_w[m])) if m.any() else None))
RES["s1_aspect_steep"] = arow
# regional seasonal cycle (low-slope) of VV for the figure
RES["s1_vv_cycle_low_slope_by_ndvi"] = {lab: [r3(np.nanmedian(VV[k][low & (Nm >= lo) & (Nm < hi)])) for k in range(12)] for lo, hi, lab in NCL}
RES["optram_cycle_low_slope_by_ndvi"] = {lab: [r3(np.nanmedian(C[k][low & (Nm >= lo) & (Nm < hi)])) for k in range(12)] for lo, hi, lab in NCL}
# cell-level association: across vegetated low-slope cells, does a larger optical winter excess go with a VV rise?
m = low & (Nm >= 0.30) & np.isfinite(vv_w) & np.isfinite(ex_w)
RES["s1_cell_corr_vegetated"] = dict(n=int(m.sum()), r_optram_excess_vs_vv_dj=r3(pearsonr(ex_w[m], vv_w[m])[0]))
m = low & np.isfinite(vv_a) & np.isfinite(ex_a)
RES["s1_cell_corr_aug_low_slope"] = dict(n=int(m.sum()), r_optram_aug_vs_vv_aug=r3(pearsonr(ex_a[m], vv_a[m])[0]))

# ------------------------------------------------------------------ B exact correction from the 20 m exports
def load_alt(prefix):
    A, am, _ = DYN.read_stack(str(N_DIR / f"{prefix}_*.tif")); A = DYN.align(A, am, months); A[~valid] = np.nan
    return flat(A)


def headline(Xv, label, mask=None):
    Xm = Xv.copy()
    if mask is not None: Xm[mask] = np.nan
    Xl, Gl, Nl = Xm[:, low], Gx[:, low], Nm[low]
    Cl = DYN.climatology(Xl, mon); nC = np.sum(np.isfinite(Cl), 0)
    pk = np.where(nC >= 9, np.argmax(np.where(np.isfinite(Cl), Cl, -np.inf), 0) + 1, np.nan)
    nval = np.sum(np.isfinite(Xl), 0)
    wm = np.where(nval >= 24, np.nanmean(np.where(np.isfinite(Xl), Xl >= 0.5, np.nan), 0) * 12, np.nan)
    wgm = np.where(nval >= 24, np.nanmean(np.where(np.isfinite(Xl) & np.isfinite(Gl), (Xl >= 0.5) & (Gl >= 0.25), np.nan), 0) * 12, np.nan)
    driest = np.argsort(np.where(np.isfinite(Cl), Cl, np.inf), 0)[:4] + 1
    in_dry = np.zeros_like(Xl, bool)
    for j in range(4): in_dry |= mon[:, None] == driest[j]
    Wb = np.nanmedian(np.where(in_dry, Xl, np.nan), 0)
    ret, _ = DYN.retention(Xl, years, mon, Wb)
    vec = lambda v: v[np.isfinite(v)]
    e_w, _ = dj_mj_aug(Cl)
    reg = np.nanmedian(Xl, 1); smr = np.nanmean(Sx[:, low], 1)
    oa = reg - DYN.climatology(reg[:, None], mon)[mon - 1, 0]; sa = smr - DYN.climatology(smr[:, None], mon)[mon - 1, 0]
    ok = np.isfinite(oa) & np.isfinite(sa); okn = ok & ~((years == 2024) & (mon == 8))
    return dict(label=label, peak_aug=r3(np.mean(vec(pk) == 8)), peak_decjan=r3(np.mean(np.isin(vec(pk), [12, 1]))),
                wet6_share=r3(np.mean(vec(wm) >= 6)), wetgreen3_share=r3(np.mean(vec(wgm) >= 3)),
                retention_median=r3(np.median(vec(ret))),
                winter_excess_mj_veg=r3(np.nanmedian(e_w[Nl >= 0.30])), winter_excess_mj_bare=r3(np.nanmedian(e_w[Nl < 0.10])),
                smap_r_regional=r3(pearsonr(oa[ok], sa[ok])[0]), smap_r_regional_excl_aug2024=r3(pearsonr(oa[okn], sa[okn])[0])), reg


Xs = load_alt("jazan_optram_season_monthly"); Xn = load_alt("jazan_optram_nonwinter_monthly")
HL = []
for lab, Xv in [("pooled edges (original)", X), ("season-specific edges, exact 20 m", Xs), ("non-winter edges all months, exact 20 m", Xn)]:
    h, reg = headline(Xv, lab); HL.append(h)
    RES.setdefault("regional_cycles", {})[lab] = [r3(np.nanmean(reg[mon == m])) for m in range(1, 13)]
RES["headline_exact"] = HL
pd.DataFrame(HL).to_csv(OUT / "headline_exact_variants.csv", index=False)
# step at season boundaries: mean regional jump Feb->Mar and Oct->Nov relative to the pooled record
def jumps(Xv):
    reg = np.nanmedian(Xv[:, low], 1); c = np.array([np.nanmean(reg[mon == m]) for m in range(1, 13)])
    return dict(feb_to_mar=r3(c[2] - c[1]), oct_to_nov=r3(c[10] - c[9]))
RES["season_boundary_jumps"] = {"pooled": jumps(X), "season-specific exact": jumps(Xs)}
Cs = DYN.climatology(Xs, mon); exs_w, _ = dj_mj_aug(Cs)
RES["season_specific_excess_by_ndvi_low_slope"] = {lab: summ(exs_w[low & (Nm >= lo) & (Nm < hi)]) for lo, hi, lab in NCL}

# ------------------------------------------------------------------ C STR / NDVI split
STR, stm, _ = DYN.read_stack(str(N_DIR / "jazan_str_monthly_*.tif")); STR = DYN.align(STR, stm, months); STR[~valid] = np.nan
STx = flat(STR); CS = DYN.climatology(STx, mon)
E = json.loads(Path(a.edges).read_text()); P = E["pooled"]
di, ds, wi, ws = P["dry_intercept"], P["dry_slope"], P["wet_intercept"], P["wet_slope"]
def wfun(s, n): return np.clip((s - di - ds * n) / ((wi - di) + (ws - ds) * n), 0, 1)
s_dj, s_mj = np.nanmean(CS[[11, 0]], 0), np.nanmean(CS[[4, 5]], 0)
n_dj, n_mj = np.nanmean(CN[[11, 0]], 0), np.nanmean(CN[[4, 5]], 0)
tot = wfun(s_dj, n_dj) - wfun(s_mj, n_mj)
str_part = 0.5 * ((wfun(s_dj, n_mj) - wfun(s_mj, n_mj)) + (wfun(s_dj, n_dj) - wfun(s_mj, n_dj)))
ndvi_part = tot - str_part
split = {}
for lo, hi, lab in NCL:
    m = low & (Nm >= lo) & (Nm < hi) & np.isfinite(tot)
    split[lab] = dict(n=int(m.sum()), w_change=r3(np.median(tot[m])), from_str=r3(np.median(str_part[m])), from_ndvi=r3(np.median(ndvi_part[m])),
                      str_change=r3(np.median((s_dj - s_mj)[m])), ndvi_change=r3(np.median((n_dj - n_mj)[m])))
RES["str_ndvi_split_low_slope"] = split

# ------------------------------------------------------------------ D clear-scene counts
NC, ncm, _ = DYN.read_stack(str(N_DIR / "jazan_nclear_monthly_*.tif")); NC = DYN.align(NC, ncm, months)
NCx = flat(NC)[:, low]
RES["clear_scenes_per_cell_month_low_slope"] = dict(
    by_month={m: r3(np.nanmedian(NCx[mon == m])) for m in range(1, 13)},
    by_year={int(y): r3(np.nanmedian(NCx[years == y])) for y in np.unique(years)})

# ------------------------------------------------------------------ E ERA5-Land
for var, fn in [("swvl1", "jazan_era5_swvl1_monthly_*.tif"), ("t2m", "jazan_era5_t2m_monthly_*.tif")]:
    A, am, _ = DYN.read_stack(str(N_DIR / fn)); A = DYN.align(A, am, months)
    Ax = flat(A)[:, low]; reg = np.nanmean(Ax, 1)
    RES[f"era5_{var}_cycle_low_slope"] = [r3(np.nanmean(reg[mon == m]) - (273.15 if var == "t2m" else 0)) for m in range(1, 13)]
    if var == "swvl1":
        Ca = DYN.climatology(Ax, mon); e_w, e_a = dj_mj_aug(Ca)
        RES["era5_swvl1_dj_minus_mj_low_slope"] = summ(e_w); RES["era5_swvl1_aug_minus_mj_low_slope"] = summ(e_a)
        oa = reg - DYN.climatology(reg[:, None], mon)[mon - 1, 0]
        xr = np.nanmedian(X[:, low], 1); xa = xr - DYN.climatology(xr[:, None], mon)[mon - 1, 0]
        sr = np.nanmean(Sx[:, low], 1); sa = sr - DYN.climatology(sr[:, None], mon)[mon - 1, 0]
        ok = np.isfinite(oa) & np.isfinite(xa) & np.isfinite(sa); okw = ok & ~np.isin(mon, [12, 1, 2])
        RES["era5_swvl1_anomaly_r"] = dict(with_optram=r3(pearsonr(oa[ok], xa[ok])[0]), with_optram_excl_decfeb=r3(pearsonr(oa[okw], xa[okw])[0]),
                                          with_smap=r3(pearsonr(oa[ok], sa[ok])[0]))
d2m = sorted(N_DIR.glob("jazan_era5_d2m_monthly_*.tif"))
RES["era5_d2m_available"] = bool(d2m)

# ------------------------------------------------------------------ F per-scene solar-geometry test
df = pd.read_csv(N_DIR / "jazan_scene_points_20230101_20260101.csv")
df = df[(df.cs_cdf >= 0.60) & (df.B12 > 0.01) & (df.B12 < 1) & df.ndvi.between(-0.2, 1)].copy()
df["date"] = pd.to_datetime(df.date); df["month"] = df.date.dt.month
dry = df[df.month.isin([11, 12, 1, 2, 5, 6])].copy()             # low-rain months only (area-mean 3 to 13 mm)
RES["scene_rows_used"] = dict(all_clear=int(len(df)), dry_months=int(len(dry)), points=int(dry.pid.nunique()))
frows = []
for st, g in dry.groupby("stratum"):
    g = g.copy()
    for v in ["str", "B12", "ndvi", "sza", "vza12"]:
        g[v + "_c"] = g[v] - g.groupby("pid")[v].transform("mean")          # within-point (fixed effects)
    Xd = np.column_stack([g.sza_c, g.vza12_c]); out = {}
    for v in ["str", "B12", "ndvi"]:
        beta, *_ = np.linalg.lstsq(Xd, g[v + "_c"].values, rcond=None)
        res = g[v + "_c"].values - Xd @ beta
        # cluster-robust SE by point
        XtX = np.linalg.inv(Xd.T @ Xd); meat = np.zeros((2, 2))
        for _, idx in g.groupby("pid").indices.items():
            s_ = Xd[idx].T @ res[idx]; meat += np.outer(s_, s_)
        se = np.sqrt(np.diag(XtX @ meat @ XtX))
        out[v] = (beta[0] * 10, se[0] * 10)                                  # per 10 degrees of solar zenith
    nmean = g.ndvi.mean()
    dW = out["str"][0] / ((P["wet_intercept"] - P["dry_intercept"]) + (P["wet_slope"] - P["dry_slope"]) * nmean)
    frows.append(dict(stratum=st, points=int(g.pid.nunique()), scenes=int(len(g)), mean_ndvi=r3(nmean), mean_str=r3(g["str"].mean()),
                      dSTR_per10deg=r3(out["str"][0]), se_STR=r3(out["str"][1]),
                      dB12_per10deg=round(float(out["B12"][0]), 4), se_B12=round(float(out["B12"][1]), 4),
                      dNDVI_per10deg=round(float(out["ndvi"][0]), 4), implied_dW_per10deg=r3(dW)))
ftab = pd.DataFrame(frows); ftab.to_csv(OUT / "scene_sza_regression_by_stratum.csv", index=False)
RES["scene_sza_regression"] = frows
# satellite-unit offsets in 2025 (same point, same calendar month, A vs C and B vs C)
d25 = df[df.date.dt.year == 2025]
pm = d25.groupby(["pid", "month", "unit"])["str"].median().unstack("unit")
uo = {}
for u in ["Sentinel-2A", "Sentinel-2B"]:
    if u in pm and "Sentinel-2C" in pm:
        d = (pm[u] - pm["Sentinel-2C"]) / pm["Sentinel-2C"]; d = d[np.isfinite(d)]
        uo[f"{u} minus 2C, relative STR"] = dict(n=int(d.size), median=r3(d.median()), q25=r3(d.quantile(.25)), q75=r3(d.quantile(.75)))
RES["unit_offsets_2025"] = uo
RES["scene_sza_range_dry_months"] = dict(may_jun=r3(dry[dry.month.isin([5, 6])].sza.median()), dec_jan=r3(dry[dry.month.isin([12, 1])].sza.median()))

(OUT / "mechanism_results.json").write_text(json.dumps(RES, indent=1, default=str))
np.savez_compressed(OUT / "mechanism_arrays.npz", vv_w=vv_w, vv_a=vv_a, ex_w=ex_w, ex_a=ex_a, Nm=Nm, low=low, terr=terr.astype("U16"),
                    pix=pix, H=H, Wd=Wd, VVc=VV, exs_w=exs_w)
print(json.dumps({k: RES[k] for k in ["s1_scenes_per_calendar_month", "headline_exact", "season_boundary_jumps", "str_ndvi_split_low_slope",
                                       "scene_sza_regression", "unit_offsets_2025", "era5_swvl1_anomaly_r"]}, indent=1, default=str))
