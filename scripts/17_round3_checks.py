"""Third review round: checks with the data already exported.

Fixed points (720 points, 2023-2025):
  P1  season-specific edges fitted within each stratum, and pooled season-specific edges, applied at the points
  P2  winter excess per year (original and sun-normalized) and the vegetated-minus-bare contrast per year
  P3  equal-sun month pairs per year
  P4  propagation of a 10% B12 decrease through STR and Eq. (1) at bare and vegetated conditions
250 m record:
  R1  monthly regression of regional W on solar zenith angle, NDVI and rainfall, Newey-West errors
  R2  upward drift of the winter excess against clear-scene counts, Sentinel-2C and NDVI
  R3  monthly wet edge with year-bootstrap intervals; dry- and wet-edge shifts between May-Jun and Dec-Jan
  R4  cropland cells: excess, seasonal amplitude and peak month under the pooled record and the variants
  R5  SMAP block agreement by vegetation share
  R6  trends with moving-block bootstrap intervals, incl. CHIRPS, with and without Sep-Jan
  R7  paired bootstrap of the SMAP correlation change for the two variants without an interval in Table 7
  D   definitions of every winter-excess population quoted in the paper

Usage: python 17_round3_checks.py --gee <base> --new <exports 2> --src <assessment dir> --samples <csv>
       --scenes <scene csv> --rev <revision dir> --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes, pearsonr
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("gee", "new", "src", "samples", "scenes", "rev", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
G, NW, S_DIR, REV, OUT = Path(a.gee), Path(a.new), Path(a.src), Path(a.rev), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(17); RES = {}
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]
P = json.load(open(HERE.parent / "params" / "optram_edges_pooled.json"))["pooled"]
DI, DS, WI, WS = P["dry_intercept"], P["dry_slope"], P["wet_intercept"], P["wet_slope"]
SEAS = json.load(open(REV / "revision_results.json"))["edges"]


def fit(d, minc=200, nmax=0.80, both=True):
    bins = np.arange(0.02, nmax + 1e-9, 0.02); b = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= minc: b.append(((lo + hi) / 2, np.percentile(s, 5), np.percentile(s, 95)))
    b = np.array(b)
    if len(b) < 6: return None
    ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
    return dict(dry_i=di, dry_s=ds, wet_i=wi, wet_s=ws)


def wfun(e, n, s):
    d = e["dry_i"] + e["dry_s"] * n; w = e["wet_i"] + e["wet_s"] * n
    return np.clip((s - d) / (w - d), 0, 1)


POOL = dict(dry_i=DI, dry_s=DS, wet_i=WI, wet_s=WS)

# ================================================================== fixed points
sc = pd.read_csv(a.scenes)
sc = sc[(sc.cs_cdf >= 0.60) & (sc.B12 > 0.01) & (sc.B12 < 1) & (sc.B8 > 0.01) & (sc.B4 > 0.005) & sc.ndvi.between(-0.2, 1)].copy()
dt = pd.to_datetime(sc.date); sc["month"] = dt.dt.month; sc["year"] = dt.dt.year
sc["wyear"] = np.where(sc.month == 12, sc.year + 1, sc.year)          # Dec belongs to the following winter
sc["S"] = np.select([sc.month.isin([12, 1]), sc.month.isin([5, 6])], ["DJ", "MJ"], "x")
winter = sc.month.isin([11, 12, 1, 2])
STRATA = ["bare_flat", "cropland", "sparse_flat", "north_slope", "south_slope", "veg_flat"]

# sun normalization (same kernels as script 13)
COEF = {"B4": (0.1690, 0.0227, 0.0574), "B8": (0.3093, 0.0330, 0.1535), "B12": (0.2658, 0.0387, 0.0639)}
def kern(sza):
    t = np.radians(sza); kv = ((np.pi / 2 - t) * np.cos(t) + np.sin(t)) / (np.cos(t) + 1) - np.pi / 4
    sec = 1 / np.cos(t) + 1; ct = np.minimum(1, 2 * np.tan(t) / sec); tt = np.arccos(ct)
    O = (tt - np.sin(tt) * np.cos(tt)) * sec / np.pi; kg = O - sec + 0.5 * (1 + np.cos(t)) / np.cos(t)
    return kv, kg
def R(b, sza): fi, fg, fv = COEF[b]; kv, kg = kern(np.asarray(sza, float)); return fi + fv * kv + fg * kg
for b in COEF: sc[b + "n"] = sc[b] * R(b, 30.0) / R(b, sc.sza.to_numpy())
sc["ndvin"] = (sc.B8n - sc.B4n) / (sc.B8n + sc.B4n); sc["strn"] = (1 - sc.B12n) ** 2 / (2 * sc.B12n)
sc["W"] = wfun(POOL, sc.ndvi, sc["str"]); sc["Wn"] = wfun(POOL, sc.ndvin, sc.strn)

# P1 season-specific edges
sc["W_seas_pooled"] = np.where(winter, wfun(SEAS["winter_NovFeb"], sc.ndvi, sc["str"]), wfun(SEAS["nonwinter"], sc.ndvi, sc["str"]))
sc["W_seas_strat"] = np.nan; P1fits = {}
for st, g in sc.groupby("stratum"):
    nmax = float(min(0.80, g.ndvi.quantile(0.99))); w_ = winter.loc[g.index]
    ew, en = fit(g[w_], minc=100, nmax=nmax), fit(g[~w_], minc=100, nmax=nmax)
    if ew is None or en is None: continue
    sc.loc[g.index, "W_seas_strat"] = np.where(w_, wfun(ew, g.ndvi, g["str"]), wfun(en, g.ndvi, g["str"]))
    P1fits[st] = dict(winter_dry_s=r3(ew["dry_s"]), other_dry_s=r3(en["dry_s"]))
cols = ["W", "W_seas_pooled", "W_seas_strat", "Wn"]
pm = sc[sc.S != "x"].groupby(["stratum", "pid", "S"])[cols].median().unstack("S")
P1 = {}
for st in STRATA:
    g = pm.loc[st]; P1[st] = {c: r3(np.nanmedian(g[(c, "DJ")] - g[(c, "MJ")])) for c in cols[:3]}
P1["fits"] = P1fits
RES["P1_season_specific_edges_at_points"] = P1

# P2 per-year excess (winter year y: Dec y-1 + Jan y against May-Jun of y)
P2 = {}
for y in (2023, 2024, 2025):
    d = sc[((sc.S == "DJ") & (sc.wyear == y)) | ((sc.S == "MJ") & (sc.year == y))]
    q = d.groupby(["stratum", "pid", "S"])[["W", "Wn", "B4", "B8", "B12"]].median().unstack("S")
    row = {}
    for st in STRATA:
        g = q.loc[st].dropna()
        row[st] = dict(points=int(len(g)), excess=r3(np.median(g[("W", "DJ")] - g[("W", "MJ")])),
                       excess_sun=r3(np.median(g[("Wn", "DJ")] - g[("Wn", "MJ")])),
                       **{f"{b}_rel": r3(np.median(g[(b, "DJ")] / g[(b, "MJ")] - 1)) for b in ("B4", "B8", "B12")})
    row["veg_minus_bare"] = r3(row["veg_flat"]["excess"] - row["bare_flat"]["excess"])
    row["veg_minus_bare_sun"] = r3(row["veg_flat"]["excess_sun"] - row["bare_flat"]["excess_sun"])
    row["note"] = "winter = Jan 2023 only" if y == 2023 else f"winter = Dec {y-1} and Jan {y}"
    P2[str(y)] = row
RES["P2_per_year"] = P2

# P3 equal-sun pairs per year (B12 relative to the same year's May-Jun median at each point)
P3 = {}
for y in (2023, 2024, 2025):
    d = sc[sc.year == y]; ref = d[d.S == "MJ"].groupby("pid").B12.median()
    d = d.assign(rel=d.B12 / d.pid.map(ref) - 1)
    m = d.groupby(["stratum", "month"]).agg(rel=("rel", "median"), sza=("sza", "median"))
    P3[str(y)] = {st: {f"{m1} vs {m2}": [r3(m.loc[(st, m1), "rel"]), r3(m.loc[(st, m2), "rel"])]
                       for m1, m2 in [(3, 9), (2, 10)] if (st, m1) in m.index and (st, m2) in m.index}
                  for st in ("bare_flat", "veg_flat")}
RES["P3_equal_sun_by_year"] = P3

# P4 propagation of a 10% B12 decrease
def str_(b): return (1 - b) ** 2 / (2 * b)
P4 = {}
for lab, n, b in [("bare (NDVI 0.07, B12 0.37)", 0.07, 0.37), ("vegetated (NDVI 0.36, B12 0.23)", 0.36, 0.23)]:
    s0, s1 = str_(b), str_(0.9 * b); den = (WI - DI) + (WS - DS) * n
    P4[lab] = dict(STR=r3(s0), dSTR=r3(s1 - s0), dSTR_relative=r3(s1 / s0 - 1), wet_minus_dry_STR=r3(den), dW=r3((s1 - s0) / den))
RES["P4_propagation_10pct_B12"] = P4
print("points done", json.dumps(P1), json.dumps(P4))

# ================================================================== 250 m
W, months, prof = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif"))
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months); W[~(V >= 0.5)] = np.nan
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months); N[~np.isfinite(W)] = np.nan
Rn, rm, _ = DYN.read_stack(str(G / "jazan_chirps_mm_monthly_*.tif")); Rn = DYN.align(Rn, rm, months)
Sm, smm, _ = DYN.read_stack(str(G / "jazan_smap_sm_surface_monthly_*.tif")); Sm = DYN.align(Sm, smm, months)
NC, ncm, _ = DYN.read_stack(str(NW / "jazan_nclear_monthly_*.tif")); NC = DYN.align(NC, ncm, months)
WS_, wsm, _ = DYN.read_stack(str(NW / "jazan_optram_season_monthly_*.tif")); WS_ = DYN.align(WS_, wsm, months); WS_[~(V >= 0.5)] = np.nan
with rasterio.open(S_DIR / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
with rasterio.open(S_DIR / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
with rasterio.open(S_DIR / "worldcover_40_fraction.tif") as s: cr = s.read(1).astype("float32")
H, Wd = el.shape; pix = np.flatnonzero(np.isfinite(el).ravel()); fl = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, Gx, Rx, Sx, NCx, XS = fl(W), fl(N), fl(Rn), fl(Sm), fl(NC), fl(WS_)
low = sl.ravel()[pix] <= 8; crop = np.nan_to_num(cr.ravel()[pix]) >= 0.30
years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months]); T = len(months); t = years + (mon - 0.5) / 12
Nm = np.nanmean(DYN.climatology(Gx, mon), 0); veg, bare = low & (Nm >= 0.30), low & (Nm < 0.10); cropl = low & crop
reg = lambda A, m: np.nanmedian(A[:, m], 1)
w_veg, w_bare, n_veg = reg(X, veg), reg(X, bare), reg(Gx, veg)
rain, smap = np.nanmean(Rx[:, low], 1), np.nanmean(Sx[:, low], 1)

# R1 monthly regression with Newey-West errors
sza_m = sc.groupby("month").sza.median().reindex(range(1, 13)).to_numpy(); sza = sza_m[mon - 1]
R1 = {}
for lab, y in [("optram_vegetated", w_veg), ("optram_bare", w_bare), ("smap", smap)]:
    rl = np.r_[np.nan, rain[:-1]]
    Xd = pd.DataFrame({"sza": sza, "ndvi_veg": n_veg, "rain": rain, "rain_lag1": rl})
    ok = np.isfinite(y) & Xd.notna().all(1).to_numpy()
    Z = (Xd[ok] - Xd[ok].mean()) / Xd[ok].std()                   # standardized predictors
    mdl = sm.OLS(y[ok], sm.add_constant(Z)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    R1[lab] = dict(n=int(ok.sum()), r2=r3(mdl.rsquared),
                   coef_per_sd={k: dict(b=r3(mdl.params[k]), ci95=[r3(v) for v in mdl.conf_int().loc[k]], p=r3(mdl.pvalues[k]))
                                for k in Z.columns})
R1["note"] = "W or SMAP level regressed on standardized monthly solar zenith angle (climatological, from the fixed points), regional NDVI of vegetated cells, rainfall and rainfall lagged one month; Newey-West errors with 3 lags"
RES["R1_regression"] = R1
print("R1", json.dumps(R1))

# R2 drift of the winter excess
rows = []
for y in range(2020, 2027):
    dj = [i for i in range(T) if (years[i] == y and mon[i] == 1) or (years[i] == y - 1 and mon[i] == 12)]
    mj = [i for i in range(T) if years[i] == y and mon[i] in (5, 6)]
    if len(dj) < 2 or len(mj) < 2: continue
    ex = np.nanmedian(np.nanmean(X[dj][:, veg], 0) - np.nanmean(X[mj][:, veg], 0))
    exb = np.nanmedian(np.nanmean(X[dj][:, bare], 0) - np.nanmean(X[mj][:, bare], 0))
    rows.append(dict(winter=f"{y-1}/{y}", excess_veg=ex, excess_bare=exb, nclear_dj=float(np.nanmedian(NCx[dj][:, veg])),
                     nclear_mj=float(np.nanmedian(NCx[mj][:, veg])), ndvi_dj_veg=float(np.nanmedian(Gx[dj][:, veg])),
                     ndvi_mj_veg=float(np.nanmedian(Gx[mj][:, veg])), s2c=int(y >= 2025)))
d2 = pd.DataFrame(rows)
s_, i_, lo_, hi_ = theilslopes(d2.excess_veg, np.arange(len(d2)))
R2 = dict(table=[{k: (r3(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
          sen_slope_per_winter=r3(s_), sen_ci95=[r3(lo_), r3(hi_)],
          r_with_nclear_dj=r3(pearsonr(d2.excess_veg, d2.nclear_dj)[0]),
          r_with_ndvi_dj=r3(pearsonr(d2.excess_veg, d2.ndvi_dj_veg)[0]),
          r_with_ndvi_mj=r3(pearsonr(d2.excess_veg, d2.ndvi_mj_veg)[0]),
          mean_before_s2c=r3(d2.excess_veg[d2.s2c == 0].mean()), mean_with_s2c=r3(d2.excess_veg[d2.s2c == 1].mean()),
          last_two_pre_s2c=r3(d2.excess_veg[d2.s2c == 0].iloc[-2:].mean()))
RES["R2_drift"] = R2
print("R2", json.dumps({k: v for k, v in R2.items() if k != "table"}))

# R3 wet edge by month with year bootstrap; DJ vs MJ shifts
smp = pd.read_csv(a.samples); smp = smp[(smp.ndvi >= 0.02) & (smp.ndvi <= 0.80)]
yrs = np.array(sorted(smp.year.unique())); by = {y: smp[smp.year == y] for y in yrs}
est = {m: fit(smp[smp.month == m], minc=60) for m in range(1, 13)}
bs = {m: [] for m in range(1, 13)}
for rep in range(200):
    d = pd.concat([by[y] for y in RNG.choice(yrs, yrs.size)], ignore_index=True)
    for m in range(1, 13):
        e = fit(d[d.month == m], minc=60)
        if e: bs[m].append((e["wet_i"] + 0.05 * e["wet_s"], e["wet_i"] + 0.40 * e["wet_s"]))
R3 = {"by_month": {}}
for m in range(1, 13):
    b = np.array(bs[m]); e = est[m]
    R3["by_month"][m] = dict(wet_at005=r3(e["wet_i"] + 0.05 * e["wet_s"]), wet_at005_ci=ci(b[:, 0]),
                             wet_at040=r3(e["wet_i"] + 0.40 * e["wet_s"]), wet_at040_ci=ci(b[:, 1]))
dj = [est[12], est[1]]; mj = [est[5], est[6]]
f = lambda es, k, n: np.mean([e[k + "_i"] + n * e[k + "_s"] for e in es])
R3["dj_minus_mj_at040"] = dict(dry=r3(f(dj, "dry", 0.4) - f(mj, "dry", 0.4)), wet=r3(f(dj, "wet", 0.4) - f(mj, "wet", 0.4)))
R3["dj_minus_mj_at005"] = dict(dry=r3(f(dj, "dry", 0.05) - f(mj, "dry", 0.05)), wet=r3(f(dj, "wet", 0.05) - f(mj, "wet", 0.05)))
RES["R3_wet_edge"] = R3
pd.DataFrame(R3["by_month"]).T.to_csv(OUT / "monthly_wet_edge_ci.csv")
print("R3", json.dumps({k: v for k, v in R3.items() if k != "by_month"}))

# R4 cropland cells
def clim_stats(A, cells, drop_djf=None):
    A = A[:, cells].copy()
    if drop_djf is not None: A[np.isin(mon, [12, 1, 2])][:, drop_djf] = np.nan
    C = DYN.climatology(A, mon); rc = np.nanmedian(C, 1)
    ex = np.nanmedian(np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[4, 5]], 0))
    pk = np.nanargmax(np.where(np.isfinite(C), C, -9), 0) + 1
    return dict(excess=r3(ex), excess_vs_aug=r3(np.nanmedian(np.nanmean(C[[11, 0]], 0) - C[7])),
                regional_amplitude=r3(np.nanmax(rc) - np.nanmin(rc)), regional_peak_month=int(np.nanargmax(rc) + 1),
                share_peak_aug=r3(np.mean(pk == 8)), share_peak_dec_jan=r3(np.mean(np.isin(pk, [12, 1]))))
Xnd = X.copy(); Xnd[np.isin(mon, [12, 1, 2])] = np.nan
R4 = dict(cells=int(cropl.sum()), pooled=clim_stats(X, cropl), season_specific=clim_stats(XS, cropl))
C2 = DYN.climatology(Xnd[:, cropl], mon); rc2 = np.nanmedian(C2, 1)
pk2 = np.nanargmax(np.where(np.isfinite(C2), C2, -9), 0) + 1
R4["dec_feb_removed"] = dict(regional_amplitude=r3(np.nanmax(rc2) - np.nanmin(rc2)), regional_peak_month=int(np.nanargmax(rc2) + 1),
                             share_peak_aug=r3(np.mean(pk2 == 8)))
for k, m in [("cropland_ndvi_ge030", cropl & (Nm >= 0.30)), ("cropland_ndvi_lt030", cropl & (Nm < 0.30))]:
    R4[k] = dict(cells=int(m.sum()), pooled=clim_stats(X, m), season_specific=clim_stats(XS, m))
RES["R4_cropland"] = R4
print("R4", json.dumps(R4))

# R5 SMAP block agreement by vegetation share
bs_ = pd.read_csv(Path(a.rev).parent / "dyn_agri" / "smap_block_stats.csv")
NmG = np.full(H * Wd, np.nan); NmG[pix] = Nm; NmG = NmG.reshape(H, Wd)
lowG = np.zeros(H * Wd, bool); lowG[pix] = low; lowG = lowG.reshape(H, Wd)
vs = []
for _, r in bs_.iterrows():
    blk = NmG[int(r.row0):int(r.row0) + 44, int(r.col0):int(r.col0) + 44]; lb = lowG[int(r.row0):int(r.row0) + 44, int(r.col0):int(r.col0) + 44]
    v = blk[lb & np.isfinite(blk)]
    vs.append(np.mean(v >= 0.30) if v.size else np.nan)
bs_["veg_share"] = vs; b5 = bs_.dropna(subset=["veg_share", "r_anom"])
med = b5.veg_share.median()
R5 = dict(blocks=int(len(b5)), r_anom_vs_veg_share=r3(pearsonr(b5.veg_share, b5.r_anom)[0]),
          median_r_low_veg=r3(b5.r_anom[b5.veg_share <= med].median()), median_r_high_veg=r3(b5.r_anom[b5.veg_share > med].median()),
          veg_share_split=r3(med), median_r_top_quartile=r3(b5.r_anom[b5.veg_share >= b5.veg_share.quantile(0.75)].median()))
RES["R5_smap_blocks_by_vegetation"] = R5
print("R5", json.dumps(R5))

# R6 trends with block bootstrap
def anom(x): c = np.array([np.nanmean(x[mon == m]) for m in range(1, 13)]); return x - c[mon - 1]
def sen_ci(x, keep):
    xa = anom(x); ok = keep & np.isfinite(xa); idx = np.flatnonzero(ok); s0 = theilslopes(xa[ok], t[ok])[0]; b = []
    for _ in range(1000):
        st = RNG.integers(0, T - 11, int(np.ceil(T / 12))); ii = np.concatenate([np.arange(q, q + 12) for q in st])[:T]
        ii = ii[ok[ii]]
        if len(np.unique(t[ii])) > 10: b.append(theilslopes(xa[ii], t[ii])[0])
    return dict(sen=r3(s0), ci95=ci(b), n=int(ok.sum()))
allm = np.ones(T, bool); nosj = ~np.isin(mon, [9, 10, 11, 12, 1]); nodjf = ~np.isin(mon, [12, 1, 2])
R6 = {}
for lab, x in [("optram_vegetated", w_veg), ("optram_bare", w_bare), ("optram_all_low_slope", reg(X, low)), ("smap", smap), ("chirps_mm", rain)]:
    R6[lab] = {"all months": sen_ci(x, allm), "without Dec-Feb": sen_ci(x, nodjf), "without Sep-Jan": sen_ci(x, nosj)}
RES["R6_trends"] = R6
print("R6", json.dumps(R6))

# R7 paired bootstrap for the two variants without intervals
Z = np.load(REV / "regional_series_variants.npz"); zm = Z["mon"]
def zan(x): c = np.array([np.nanmean(x[zm == k]) for k in range(1, 13)]); return x - c[zm - 1]
sa = zan(Z["smap"]); base = zan(Z["original"])
Xr = X.copy(); Xr[np.ix_(np.isin(mon, [12, 1, 2]), (low & (Nm >= 0.30)))] = np.nan
row2 = zan(np.nanmedian(Xr[:, low], 1)); orig_check = zan(np.nanmedian(X[:, low], 1))
AN = np.load(REV / "regional_series_anchor.npz")
def paired(x0, x1, y, reps=2000):
    ok = np.isfinite(x0) & np.isfinite(x1) & np.isfinite(y); n = len(y); idx = np.arange(n)
    def rr(ii, x): ii = ii[ok[ii]]; return np.corrcoef(x[ii], y[ii])[0, 1]
    d0 = rr(idx, x1) - rr(idx, x0); ds = []
    for _ in range(reps):
        st = RNG.integers(0, n - 11, int(np.ceil(n / 12))); ii = np.concatenate([np.arange(q, q + 12) for q in st])[:n]
        ds.append(rr(ii, x1) - rr(ii, x0))
    return dict(r0=r3(rr(idx, x0)), r1=r3(rr(idx, x1)), diff=r3(d0), ci95=ci(ds))
R7 = {"dec_feb_removed_where_ndvi_ge030": paired(orig_check, row2, sa),
      "month_specific_dry_edge_approx": paired(zan(AN["pooled"]), zan(AN["anchored"]), sa)}
RES["R7_table7_intervals"] = R7
print("R7", json.dumps(R7))

# D definitions
X2 = json.load(open(REV / "extra" / "extra_checks.json"))["X2_standardised_changes"]["optram_vegetated"]
C = DYN.climatology(X[:, veg], mon)
RES["D_excess_definitions"] = [
    dict(value=r3(np.nanmedian(np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[4, 5]], 0))), population="median over 5,213 low-slope cells with record-mean NDVI >= 0.30 of each cell's climatological Dec-Jan minus May-Jun W", where="Sections 4.2, 4.6, Table 7"),
    dict(value=0.264, population="mean of the seven per-winter medians over the same cells", where="Section 4.2, Table S6"),
    dict(value=0.255, population="median over the 4,844 low-slope cells with record-mean NDVI 0.30 to 0.50", where="Table 5"),
    dict(value=X2["dj_minus_mj"], population="climatological Dec-Jan minus May-Jun of the regional monthly median W of the same 5,213 cells", where="Table S7"),
    dict(value=0.319, population="median over 120 vegetated-flat fixed points (20 m, single scenes, 2023 to 2025)", where="Table 6")]
json.dump(RES, open(OUT / "round3_checks.json", "w"), indent=1, default=str)
print("D", json.dumps(RES["D_excess_definitions"]))
