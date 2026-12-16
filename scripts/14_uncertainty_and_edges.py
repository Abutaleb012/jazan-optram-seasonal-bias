"""Uncertainty and edge-specification tests (answers to the second review round).

U1  Year-bootstrap 95% intervals (2000 resamples of the eight years) for the pooled, winter and non-winter
    edges, and for the dry edge at NDVI 0.05 and 0.40 by calendar month.
U2  Winter excess (Dec-Jan minus May-Jun) year by year, on vegetated (NDVI >= 0.30) and bare (< 0.10)
    low-slope cells; year-bootstrap interval; sign test; the record without 2024.
U3  Winter/August ratios with year-bootstrap intervals (OPTRAM, SMAP, ERA5-Land) and spatial-block
    bootstrap intervals (Sentinel-1, which exists only as a monthly climatology).
U4  Paired moving-block bootstrap of the difference in the SMAP anomaly correlation between variants.
E1  Edge form on the fixed scene points: linear pooled, quadratic pooled, non-parametric (bin percentiles),
    and stratum-specific linear edges; Dec-Jan minus May-Jun excess per stratum under each.
E2  Composition of high-NDVI cell-months (cropland share, terrain) in Dec-Jan, May-Jun and August.

Usage: python 14_uncertainty_and_edges.py --gee <base exports> --new <exports 2> --src <assessment dir>
       --samples <edge samples csv> --scenes <scene points csv> --s1 <mechanism_arrays.npz> --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes, binomtest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore", category=RuntimeWarning)
RNG = np.random.default_rng(14)
REPS = 2000

ap = argparse.ArgumentParser()
for k in ("gee", "new", "src", "samples", "scenes", "s1", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
G, NW, S_DIR, OUT = Path(a.gee), Path(a.new), Path(a.src), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = {}


def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]


def fit(d, plo=5, phi=95, nmax=0.80, minc=200, deg=1):
    bins = np.arange(0.02, nmax + 1e-9, 0.02); b = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= minc: b.append(((lo + hi) / 2, np.percentile(s, plo), np.percentile(s, phi)))
    b = np.array(b)
    if len(b) < 6: return None
    if deg == 1:
        ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
        return dict(dry=np.array([ds, di]), wet=np.array([ws, wi]), bins=b)
    return dict(dry=np.polyfit(b[:, 0], b[:, 1], deg), wet=np.polyfit(b[:, 0], b[:, 2], deg), bins=b)


def wq(e, ndvi, str_):
    d, w = np.polyval(e["dry"], ndvi), np.polyval(e["wet"], ndvi)
    return np.clip((str_ - d) / (w - d), 0, 1)


def w_np(e, ndvi, str_):
    b = e["bins"]; d = np.interp(ndvi, b[:, 0], b[:, 1]); w = np.interp(ndvi, b[:, 0], b[:, 2])
    return np.clip((str_ - d) / (w - d), 0, 1)


# ------------------------------------------------------------------ U1 edges, year bootstrap
smp = pd.read_csv(a.samples); smp = smp[(smp.ndvi >= 0.02) & (smp.ndvi <= 0.80)]
yrs = np.array(sorted(smp.year.unique())); by_year = {y: smp[smp.year == y] for y in yrs}
isw = lambda d: d.month.isin([11, 12, 1, 2])
CACHE = OUT / "u1_cache.json"
def run_u1():
    keys = ["pooled_dry_i", "pooled_dry_s", "pooled_wet_i", "pooled_wet_s", "winter_dry_s", "nonwinter_dry_s",
            "winter_dry_at005", "nonwinter_dry_at005", "winter_dry_at040", "nonwinter_dry_at040"]
    B = {k: [] for k in keys}; MB = {m: {"at005": [], "at040": [], "slope": []} for m in range(1, 13)}
    for rep in range(1000 + 1):
        ys = yrs if rep == 0 else RNG.choice(yrs, yrs.size)
        d = pd.concat([by_year[y] for y in ys], ignore_index=True)
        P, Wn, Nw = fit(d), fit(d[isw(d)], minc=100), fit(d[~isw(d)], minc=100)
        vals = dict(pooled_dry_i=P["dry"][1], pooled_dry_s=P["dry"][0], pooled_wet_i=P["wet"][1], pooled_wet_s=P["wet"][0],
                    winter_dry_s=Wn["dry"][0], nonwinter_dry_s=Nw["dry"][0],
                    winter_dry_at005=np.polyval(Wn["dry"], 0.05), nonwinter_dry_at005=np.polyval(Nw["dry"], 0.05),
                    winter_dry_at040=np.polyval(Wn["dry"], 0.40), nonwinter_dry_at040=np.polyval(Nw["dry"], 0.40))
        if rep == 0: EST = vals; continue
        for k in keys: B[k].append(vals[k])
        if rep <= 300:                                         # monthly edges: fewer resamples (slower)
            for m in range(1, 13):
                e = fit(d[d.month == m], minc=60)
                if e is None: continue
                MB[m]["at005"].append(np.polyval(e["dry"], 0.05)); MB[m]["at040"].append(np.polyval(e["dry"], 0.40)); MB[m]["slope"].append(e["dry"][0])
    U1 = {k: dict(estimate=r3(EST[k]), ci95=ci(B[k])) for k in keys}
    U1["winter_minus_nonwinter_dry_at040"] = dict(estimate=r3(EST["winter_dry_at040"] - EST["nonwinter_dry_at040"]),
                                                  ci95=ci(np.array(B["winter_dry_at040"]) - np.array(B["nonwinter_dry_at040"])))
    U1["winter_minus_nonwinter_dry_at005"] = dict(estimate=r3(EST["winter_dry_at005"] - EST["nonwinter_dry_at005"]),
                                                  ci95=ci(np.array(B["winter_dry_at005"]) - np.array(B["nonwinter_dry_at005"])))
    mo = {}
    for m in range(1, 13):
        e = fit(smp[smp.month == m], minc=60)
        mo[m] = dict(dry_at005=r3(np.polyval(e["dry"], 0.05)), dry_at005_ci=ci(MB[m]["at005"]),
                     dry_at040=r3(np.polyval(e["dry"], 0.40)), dry_at040_ci=ci(MB[m]["at040"]),
                     dry_slope=r3(e["dry"][0]), dry_slope_ci=ci(MB[m]["slope"]))
    U1["by_month"] = mo; U1["years"] = [int(y) for y in yrs]
    pd.DataFrame(mo).T.to_csv(OUT / "monthly_dry_edge_ci.csv")
    return U1
if CACHE.exists(): U1 = json.load(open(CACHE))
else:
    U1 = run_u1(); json.dump(U1, open(CACHE, "w"), default=str)
RES["U1_edges_year_bootstrap"] = U1
print("U1 done")

# ------------------------------------------------------------------ 250 m inputs
W, months, prof = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif"))
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months); W[~(V >= 0.5)] = np.nan
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months); N[~np.isfinite(W)] = np.nan
Sm, sm, _ = DYN.read_stack(str(G / "jazan_smap_sm_surface_monthly_*.tif")); Sm = DYN.align(Sm, sm, months)
E5, e5m, _ = DYN.read_stack(str(NW / "jazan_era5_swvl1_monthly_*.tif")); E5 = DYN.align(E5, e5m, months)
with rasterio.open(S_DIR / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
with rasterio.open(S_DIR / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
with rasterio.open(S_DIR / "worldcover_40_fraction.tif") as s: cr = s.read(1).astype("float32")
pix = np.flatnonzero(np.isfinite(el).ravel())
fl = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, Gx, Sx, Ex = fl(W), fl(N), fl(Sm), fl(E5)
slv, elv, crv = sl.ravel()[pix], el.ravel()[pix], np.nan_to_num(cr.ravel()[pix])
years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months])
low = slv <= 8
Nm = np.nanmean(DYN.climatology(Gx, mon), 0)
veg, bare = low & (Nm >= 0.30), low & (Nm < 0.10)

# ------------------------------------------------------------------ U2 winter excess year by year
def yr_ex(Xs, y, cells):
    dj = [k for k in range(len(months)) if (years[k] == y and mon[k] == 1) or (years[k] == y - 1 and mon[k] == 12)]
    mj = [k for k in range(len(months)) if years[k] == y and mon[k] in (5, 6)]
    if len(dj) < 2 or len(mj) < 2: return np.nan
    return float(np.nanmedian(np.nanmean(Xs[dj][:, cells], 0) - np.nanmean(Xs[mj][:, cells], 0)))
U2 = {}
for lab, cells in [("vegetated_ge030", veg), ("bare_lt010", bare)]:
    ys = [y for y in range(2020, 2027)]
    v = {y: yr_ex(X, y, cells) for y in ys}
    vv = np.array([x for x in v.values() if np.isfinite(x)])
    bs = [np.mean(RNG.choice(vv, vv.size)) for _ in range(REPS)]
    vv24 = np.array([x for y, x in v.items() if np.isfinite(x) and y not in (2024, 2025)])   # winter 2024/25 straddles 2024
    U2[lab] = dict(by_winter={f"Dec {y-1} - Jan {y}": r3(x) for y, x in v.items()}, mean=r3(vv.mean()), ci95_year_bootstrap=ci(bs),
                   positive_winters=int((vv > 0).sum()), winters=int(vv.size),
                   sign_test_p=r3(binomtest(int((vv > 0).sum()), int(vv.size), 0.5, alternative="greater").pvalue),
                   mean_without_2024=r3(vv24.mean()), winters_without_2024=int(vv24.size))
RES["U2_winter_excess_by_year"] = U2
print("U2", json.dumps(U2))

# ------------------------------------------------------------------ U3 ratios
CL = [(-1, 0.10, "< 0.10"), (0.10, 0.15, "0.10-0.15"), (0.15, 0.30, "0.15-0.30"), (0.30, 0.50, "0.30-0.50"), (0.50, 2, "> 0.50")]
ylist = np.array(sorted(set(years)))
def clim_from(Xs, ys):
    """climatology from a resampled list of years (duplicates count twice)"""
    idx = np.concatenate([np.flatnonzero(years == y) for y in ys])
    return DYN.climatology(Xs[idx], mon[idx], min_years=1)
def ratio_cells(C, cells):
    ew = np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[4, 5]], 0); ea = C[7] - np.nanmean(C[[4, 5]], 0)
    return np.nanmedian(ew[cells]) / np.nanmedian(ea[cells])
def ratio_reg(Xs):
    c = np.nanmean(Xs, 1); cc = np.array([np.nanmean(c[mon == m]) for m in range(1, 13)])
    return (cc[[11, 0]].mean() - cc[[4, 5]].mean()) / (cc[7] - cc[[4, 5]].mean())
Xl = X[:, low]; Nl = Nm[low]
U3 = {"optram": {}, "smap": None, "era5": None, "s1_vv": {}}
for lo, hi, lab in CL:
    cells = (Nl >= lo) & (Nl < hi)
    est = ratio_cells(DYN.climatology(Xl[:, cells], mon), slice(None))
    bs = [ratio_cells(clim_from(Xl[:, cells], RNG.choice(ylist, ylist.size)), slice(None)) for _ in range(300)]
    U3["optram"][lab] = dict(estimate=r3(est), ci95=ci(bs))
for nm_, Xs in [("smap", Sx[:, low]), ("era5", Ex[:, low])]:
    est = ratio_reg(Xs)
    bs = []
    for _ in range(REPS):
        ys = RNG.choice(ylist, ylist.size); idx = np.concatenate([np.flatnonzero(years == y) for y in ys])
        c = np.nanmean(Xs[idx], 1); mm = mon[idx]; cc = np.array([np.nanmean(c[mm == m]) for m in range(1, 13)])
        bs.append((cc[[11, 0]].mean() - cc[[4, 5]].mean()) / (cc[7] - cc[[4, 5]].mean()))
    U3[nm_] = dict(estimate=r3(est), ci95=ci(bs))
S1 = np.load(a.s1, allow_pickle=True)
vv_w, vv_a, s1low, s1Nm, s1pix, Wd_ = S1["vv_w"], S1["vv_a"], S1["low"], S1["Nm"], S1["pix"], int(S1["Wd"])
rr, cc_ = np.divmod(s1pix, Wd_); blk = (rr // 20) * 10000 + (cc_ // 20)          # 5 km blocks
for lo, hi, lab in CL:
    m = s1low & (s1Nm >= lo) & (s1Nm < hi) & np.isfinite(vv_w) & np.isfinite(vv_a)
    ub = np.unique(blk[m]); groups = {b: np.flatnonzero(m & (blk == b)) for b in ub}
    est = np.median(vv_w[m]) / np.median(vv_a[m]); bs = []
    for _ in range(500):
        ii = np.concatenate([groups[b] for b in RNG.choice(ub, ub.size)])
        bs.append(np.median(vv_w[ii]) / np.median(vv_a[ii]))
    U3["s1_vv"][lab] = dict(estimate=r3(est), ci95=ci(bs), blocks=int(ub.size))
RES["U3_winter_august_ratios"] = U3
print("U3", json.dumps(U3))

# ------------------------------------------------------------------ U4 SMAP correlation differences
Z = np.load(HERE.parent / "results" / "regional_series_variants.npz") if (HERE.parent / "results" / "regional_series_variants.npz").exists() else None
def anom(x, m): c = np.array([np.nanmean(x[m == k]) for k in range(1, 13)]); return x - c[m - 1]
if Z is None: Z = np.load(Path(a.out).parent / "regional_series_variants.npz")
zm, sa = Z["mon"], anom(Z["smap"], Z["mon"])
U4 = {}
base = anom(Z["original"], zm)
for k in ["pooled_approx_pipeline", "non-winter_edges_for_all_months", "season-specific_edges"]:
    oa = anom(Z[k], zm); ok = np.isfinite(oa) & np.isfinite(sa) & np.isfinite(base); n = ok.sum()
    x0, x1, y = base[ok], oa[ok], sa[ok]
    d0 = np.corrcoef(x1, y)[0, 1] - np.corrcoef(x0, y)[0, 1]; ds = []
    for _ in range(REPS):
        st = RNG.integers(0, n - 12 + 1, int(np.ceil(n / 12))); ii = np.concatenate([np.arange(s, s + 12) for s in st])[:n]
        ds.append(np.corrcoef(x1[ii], y[ii])[0, 1] - np.corrcoef(x0[ii], y[ii])[0, 1])
    U4[k] = dict(r=r3(np.corrcoef(x1, y)[0, 1]), r_original=r3(np.corrcoef(x0, y)[0, 1]), diff=r3(d0), diff_ci95=ci(ds))
RES["U4_smap_r_differences"] = U4
print("U4", json.dumps(U4))

# ------------------------------------------------------------------ E1 edge form on the fixed points
sc = pd.read_csv(a.scenes)
sc = sc[(sc.cs_cdf >= 0.60) & (sc.B12 > 0.01) & (sc.B12 < 1) & sc.ndvi.between(-0.2, 1)].copy()
sc["month"] = pd.to_datetime(sc.date).dt.month
sc["S"] = np.select([sc.month.isin([12, 1]), sc.month.isin([5, 6])], ["DJ", "MJ"], "x")
ELIN, EQ = fit(smp), fit(smp, deg=2)
sc["W_lin"] = wq(ELIN, sc.ndvi, sc["str"]); sc["W_quad"] = wq(EQ, sc.ndvi, sc["str"]); sc["W_np"] = w_np(ELIN, sc.ndvi, sc["str"])
sc["W_strat"] = np.nan
for st, g in sc.groupby("stratum"):
    e = fit(g.rename(columns={}), minc=200, nmax=float(min(0.80, g.ndvi.quantile(0.99))))
    if e is not None: sc.loc[g.index, "W_strat"] = wq(e, g.ndvi, g["str"])
E1 = {}
cols = ["W_lin", "W_quad", "W_np", "W_strat"]
pm = sc[sc.S != "x"].groupby(["stratum", "pid", "S"])[cols].median().unstack("S")
for st in pm.index.get_level_values(0).unique():
    g = pm.loc[st]; row = {}
    for c in cols:
        ex = (g[(c, "DJ")] - g[(c, "MJ")]).dropna().to_numpy()
        bs = np.median(ex[RNG.integers(0, ex.size, (REPS, ex.size))], 1)
        row[c] = dict(excess=r3(np.median(ex)), ci95=ci(bs))
    E1[st] = row
E1["quadratic_coefficients"] = dict(dry=[r3(v) for v in EQ["dry"]], wet=[r3(v) for v in EQ["wet"]])
RES["E1_edge_form_scene_points"] = E1
print("E1", json.dumps(E1))

# ------------------------------------------------------------------ E2 composition of high-NDVI cell-months
E2 = {}
for lab, ms in [("Dec-Jan", (12, 1)), ("May-Jun", (5, 6)), ("Aug", (8,))]:
    k = np.isin(mon, ms)
    G_ = Gx[k][:, low]; hi = G_ >= 0.30
    crop_share = np.nansum(hi * (crv[low] >= 0.30)[None, :]) / np.nansum(hi)
    E2[lab] = dict(cellmonths=int(np.nansum(hi)), cropland_share=r3(crop_share),
                   median_elevation=r3(np.nanmedian(np.broadcast_to(elv[low], G_.shape)[hi])),
                   median_record_ndvi=r3(np.nanmedian(np.broadcast_to(Nm[low], G_.shape)[hi])))
RES["E2_composition_ndvi_ge030"] = E2
print("E2", json.dumps(E2))

json.dump(RES, open(OUT / "uncertainty_edges.json", "w"), indent=1)
