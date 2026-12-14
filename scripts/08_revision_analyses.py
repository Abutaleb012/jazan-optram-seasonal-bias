"""Revision analyses for Paper 1 (answers to reviewers), from the existing Earth Engine exports.

1  Winter excess by terrain class and NDVI class (n, median, IQR), all terrain and low-slope terrain
2  Bare-soil control (record-mean NDVI < 0.10) by elevation band and aspect
3  Cropland subset (WorldCover cropland fraction >= 0.30, low-slope terrain)
4  Season-stratified edges from the 20 m samples (winter Nov-Feb vs other months), with percentile sensitivity
5  Approximate correction at 250 m: STR recovered from W, then W recomputed with season-specific edges
6  Headline products with and without the suspect months (Dec-Feb where record-mean NDVI >= 0.30)
7  Robustness: moving-block bootstrap of the SMAP correlation, trend with FDR control, trend 2019-2024,
   Pettitt step test, NDVI-stratified trend on all cells, retention uncertainty and SMAP retention

Usage: python 08_revision_analyses.py --gee <exports dir> --src <assessment dir> --samples <csv> --out <dir>
"""
import argparse, importlib.util, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes, pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore", category=RuntimeWarning)
RNG = np.random.default_rng(42)

ap = argparse.ArgumentParser()
ap.add_argument("--gee", required=True); ap.add_argument("--src", required=True)
ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
G_DIR, S_DIR, OUT = Path(a.gee), Path(a.src), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = {}

def rd(p):
    with rasterio.open(p) as s:
        x = s.read(1).astype("float32")
        if s.nodata is not None: x[x == s.nodata] = np.nan
        return x, s.profile

# ------------------------------------------------------------------ inputs
W, months, prof = DYN.read_stack(str(G_DIR / "jazan_optram_monthly_*.tif"))
T, H, Wd = W.shape
V, vm, _ = DYN.read_stack(str(G_DIR / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months)
W[~(V >= 0.5)] = np.nan
N, nm, _ = DYN.read_stack(str(G_DIR / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months); N[~np.isfinite(W)] = np.nan
R, rm, _ = DYN.read_stack(str(G_DIR / "jazan_chirps_mm_monthly_*.tif")); R = DYN.align(R, rm, months)
S, sm, _ = DYN.read_stack(str(G_DIR / "jazan_smap_sm_surface_monthly_*.tif")); S = DYN.align(S, sm, months)
el, _ = rd(S_DIR / "elevation.tif"); sl, _ = rd(S_DIR / "slope.tif")
crop, _ = rd(S_DIR / "worldcover_40_fraction.tif")
inside = np.isfinite(el)
pix = np.flatnonzero(inside.ravel())
X = W.reshape(T, -1)[:, pix]; Gx = N.reshape(T, -1)[:, pix]
Rx = R.reshape(T, -1)[:, pix]; Sx = S.reshape(T, -1)[:, pix]
elv = el.ravel()[pix]; slv = sl.ravel()[pix]; crv = np.nan_to_num(crop.ravel()[pix])
years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months]); t = years + (mon - 0.5) / 12
low = slv <= 8

# aspect from the DEM (degrees clockwise from north, direction the slope faces)
z = np.where(np.isfinite(el), el, np.nanmin(el))
drow, dcol = np.gradient(z, 250.0)
east, north = -dcol, drow
asp = (np.degrees(np.arctan2(east, north)) + 360) % 360
aspv = asp.ravel()[pix]
asp_cls = np.select([(aspv >= 315) | (aspv < 45), aspv < 135, aspv < 225], ["N", "E", "S"], "W")

C = DYN.climatology(X, mon); CN = DYN.climatology(Gx, mon)
Nm = np.nanmean(CN, 0)                                   # record-mean NDVI (mean of monthly climatology)
win = np.nanmean(C[[11, 0]], 0); mj = np.nanmean(C[[4, 5]], 0); aug = C[7]
ex_mj, ex_aug = win - mj, win - aug
terr = np.select([(elv < 100) & (slv < 2), (elv >= 100) & (elv < 400) & (slv < 4), (elv >= 400) & (elv < 1000), elv >= 1000],
                 ["Coastal plain", "Inland plain", "Foothills", "Mountains"], "Other")
NCL = [(-1, 0.15, "below 0.15"), (0.15, 0.30, "0.15 to 0.30"), (0.30, 0.50, "0.30 to 0.50"), (0.50, 2, "above 0.50")]

def summ(v):
    v = v[np.isfinite(v)]
    if v.size == 0: return dict(n=0)
    return dict(n=int(v.size), median=round(float(np.median(v)), 3), q25=round(float(np.percentile(v, 25)), 3),
                q75=round(float(np.percentile(v, 75)), 3), mean=round(float(v.mean()), 3))

# ------------------------------------------------------------------ 1 Table 4 rebuild
rows = []
for dom, dm in [("all terrain", np.ones_like(low)), ("low-slope", low)]:
    for tc in ["Coastal plain", "Inland plain", "Foothills", "Mountains"]:
        for lo, hi, lab in NCL:
            m = dm & (terr == tc) & (Nm >= lo) & (Nm < hi)
            s1, s2 = summ(ex_mj[m]), summ(ex_aug[m])
            rows.append(dict(domain=dom, terrain=tc, ndvi=lab, n=s1.get("n", 0), excess_mj_median=s1.get("median"),
                             excess_mj_q25=s1.get("q25"), excess_mj_q75=s1.get("q75"), excess_aug_median=s2.get("median")))
tab4 = pd.DataFrame(rows); tab4.to_csv(OUT / "table4_winter_excess_by_class.csv", index=False)
RES["table4_file"] = "table4_winter_excess_by_class.csv"

# ------------------------------------------------------------------ 2 bare-soil control
bare = Nm < 0.10
bc = []
for lab, m in [("below 100 m", elv < 100), ("100 to 400 m", (elv >= 100) & (elv < 400)), ("400 to 1,000 m", (elv >= 400) & (elv < 1000)), ("above 1,000 m", elv >= 1000)]:
    bc.append(dict(group=lab, **{f"bare_{k}": v for k, v in summ(ex_mj[bare & m]).items()},
                   **{f"veg_{k}": v for k, v in summ(ex_mj[(Nm >= 0.30) & m]).items()}))
for asl in ["N", "E", "S", "W"]:
    m = (slv > 12) & (asp_cls == asl)
    bc.append(dict(group=f"slope > 12°, {asl}-facing", **{f"bare_{k}": v for k, v in summ(ex_mj[bare & m]).items()},
                   **{f"veg_{k}": v for k, v in summ(ex_mj[(Nm >= 0.30) & m]).items()}))
pd.DataFrame(bc).to_csv(OUT / "bare_soil_control.csv", index=False)
RES["bare_all_low_slope"] = summ(ex_mj[bare & low]); RES["veg_ge030_low_slope"] = summ(ex_mj[(Nm >= 0.30) & low])

# ------------------------------------------------------------------ 3 cropland subset
cm = low & (crv >= 0.30)
RES["cropland"] = dict(cells=int(cm.sum()), km2=round(cm.sum() * 0.0625),
                       ndvi_record_mean_median=round(float(np.nanmedian(Nm[cm])), 3),
                       winter_excess_mj=summ(ex_mj[cm]), winter_excess_aug=summ(ex_aug[cm]),
                       climatology_median=[round(float(np.nanmedian(C[k][cm])), 3) for k in range(12)])
for lo, hi, lab in NCL:
    m1 = low & (Nm >= lo) & (Nm < hi)
    RES["cropland"][f"ndvi {lab}"] = dict(crop=summ(ex_mj[m1 & (crv >= 0.30)]), noncrop=summ(ex_mj[m1 & (crv < 0.05)]))

# ------------------------------------------------------------------ 10 low-slope seasonal cycle by terrain class
RES["seasonal_cycle_low_slope"] = {tc: dict(cells=int((low & (terr == tc)).sum()),
                                            median=[round(float(np.nanmedian(C[k][low & (terr == tc)])), 3) for k in range(12)])
                                   for tc in ["Coastal plain", "Inland plain", "Foothills", "Mountains"]}
RES["seasonal_cycle_all_terrain"] = {tc: [round(float(np.nanmean(C[k][terr == tc])), 3) for k in range(12)]
                                     for tc in ["Coastal plain", "Inland plain", "Foothills", "Mountains"]}

# ------------------------------------------------------------------ 4 season-stratified edges
smp = pd.read_csv(a.samples)
smp = smp[(smp.ndvi >= 0.02) & (smp.ndvi <= 0.80)]
def fit(d, plo=5, phi=95, nmax=0.80, minc=200):
    bins = np.arange(0.02, nmax + 1e-9, 0.02); b = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = d.str[(d.ndvi >= lo) & (d.ndvi < hi)].values
        if s.size >= minc: b.append(((lo + hi) / 2, np.percentile(s, plo), np.percentile(s, phi)))
    b = np.array(b)
    ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
    return dict(dry_i=float(di), dry_s=float(ds), wet_i=float(wi), wet_s=float(ws), nbins=len(b), ndvi_max=float(b[-1, 0]), n=int(len(d)))
isw = smp.month.isin([11, 12, 1, 2])
E = {"pooled": fit(smp), "winter_NovFeb": fit(smp[isw], minc=100), "nonwinter": fit(smp[~isw], minc=100),
     "pooled_bins_to_060": fit(smp, nmax=0.60)}
for plo, phi in [(1, 99), (10, 90)]:
    E[f"winter_p{plo}"] = fit(smp[isw], plo, phi, minc=100); E[f"nonwinter_p{plo}"] = fit(smp[~isw], plo, phi, minc=100)
E["by_month"] = {int(m): fit(smp[smp.month == m], minc=60) for m in range(1, 13)}
E["winter_share_of_samples"] = round(float(isw.mean()), 3)
RES["edges"] = E

# ------------------------------------------------------------------ 5 approximate correction at 250 m
P = E["pooled"]
def edges_at(n, e): return e["dry_i"] + e["dry_s"] * n, e["wet_i"] + e["wet_s"] * n
d0, w0 = edges_at(Gx, P)
interior = np.isfinite(X) & (X > 0.0) & (X < 1.0)
STR = np.where(interior, d0 + X * (w0 - d0), np.nan)        # STR consistent with W at the 250 m NDVI (approximate)
RES["share_cellmonths_clipped"] = dict(at_0=round(float(np.mean(X[np.isfinite(X)] <= 0.0)), 4),
                                       at_1=round(float(np.mean(X[np.isfinite(X)] >= 1.0)), 4))
def w_from(ew, enw):
    out = np.full_like(X, np.nan)
    for k in range(T):
        e = ew if mon[k] in (11, 12, 1, 2) else enw
        d, w = edges_at(Gx[k], e); out[k] = np.clip((STR[k] - d) / (w - d), 0, 1)
    return out
Wseas = w_from(E["winter_NovFeb"], E["nonwinter"])           # season-specific edges
Wnw = w_from(E["nonwinter"], E["nonwinter"])                 # non-winter edges applied to all months
Wpool = w_from(P, P)                                         # same pipeline with pooled edges (reference)
VAR = {"pooled (approx. pipeline)": Wpool, "non-winter edges for all months": Wnw, "season-specific edges": Wseas}

def headline(Xv, label, mask=None):
    Xm = Xv.copy()
    if mask is not None: Xm[mask] = np.nan
    Xl = Xm[:, low]; Gl = Gx[:, low]; Nl = Nm[low]
    Cl = DYN.climatology(Xl, mon); nC = np.sum(np.isfinite(Cl), 0)
    Cf = np.where(np.isfinite(Cl), Cl, -np.inf); pk = np.where(nC >= 9, np.argmax(Cf, 0) + 1, np.nan)
    amp = np.where(nC >= 9, np.nanmax(Cl, 0) - np.nanmin(Cl, 0), np.nan)
    nval = np.sum(np.isfinite(Xl), 0)
    wet = np.where(np.isfinite(Xl), Xl >= 0.5, np.nan); wm = np.where(nval >= 24, np.nanmean(wet, 0) * 12, np.nan)
    wg = np.where(np.isfinite(Xl) & np.isfinite(Gl), (Xl >= 0.5) & (Gl >= 0.25), np.nan)
    wgm = np.where(nval >= 24, np.nanmean(wg, 0) * 12, np.nan)
    Cd = np.where(np.isfinite(Cl), Cl, np.inf); driest = np.argsort(Cd, 0)[:4] + 1
    in_dry = np.zeros_like(Xl, bool)
    for j in range(4): in_dry |= mon[:, None] == driest[j]
    Wb = np.nanmedian(np.where(in_dry, Xl, np.nan), 0)
    ret, _ = DYN.retention(Xl, years, mon, Wb)
    vec = lambda v: v[np.isfinite(v)]
    reg = np.nanmedian(Xl, 1)
    out = dict(label=label,
               peak_aug=round(float(np.mean(vec(pk) == 8)), 3), peak_decjan=round(float(np.mean(np.isin(vec(pk), [12, 1]))), 3),
               peak_julsep=round(float(np.mean(np.isin(vec(pk), [7, 8, 9]))), 3),
               amplitude_median=round(float(np.median(vec(amp))), 3), mean_median=round(float(np.nanmedian(np.nanmean(Xl, 0))), 3),
               wet6_share=round(float(np.mean(vec(wm) >= 6)), 3), wetgreen1_share=round(float(np.mean(vec(wgm) >= 1)), 3),
               wetgreen3_share=round(float(np.mean(vec(wgm) >= 3)), 3), retention_median=round(float(np.median(vec(ret))), 3),
               winter_excess_mj_veg=round(float(np.nanmedian((np.nanmean(Cl[[11, 0]], 0) - np.nanmean(Cl[[4, 5]], 0))[Nl >= 0.30])), 3),
               winter_excess_mj_bare=round(float(np.nanmedian((np.nanmean(Cl[[11, 0]], 0) - np.nanmean(Cl[[4, 5]], 0))[Nl < 0.10])), 3))
    sm = np.nanmean(Sx[:, low], 1); oa = reg - DYN.climatology(reg[:, None], mon)[mon - 1, 0]
    sa = sm - DYN.climatology(sm[:, None], mon)[mon - 1, 0]; ok = np.isfinite(oa) & np.isfinite(sa)
    out["smap_r_regional"] = round(float(pearsonr(oa[ok], sa[ok])[0]), 3)
    okn = ok & ~((years == 2024) & (mon == 8)); out["smap_r_regional_excl_aug2024"] = round(float(pearsonr(oa[okn], sa[okn])[0]), 3)
    return out, oa, sa

suspect = np.zeros_like(X, bool)
suspect[np.isin(mon, [12, 1, 2])[:, None] & (Nm >= 0.30)[None, :]] = True
RES["share_cells_flagged"] = round(float(np.mean((Nm >= 0.30)[low])), 3)
HL = []
h, oa, sa = headline(X, "original"); HL.append(h)
h, *_ = headline(X, "Dec-Feb removed where NDVI >= 0.30", suspect); HL.append(h)
h, *_ = headline(X, "Dec-Feb removed everywhere", np.isin(mon, [12, 1, 2])[:, None] & np.ones((1, X.shape[1]), bool)); HL.append(h)
for k, v in VAR.items():
    h, *_ = headline(v, k); HL.append(h)
RES["headline_variants"] = HL
pd.DataFrame(HL).to_csv(OUT / "headline_products_variants.csv", index=False)

# ------------------------------------------------------------------ 7 robustness
def mbb_r(x, y, block=12, reps=2000):
    n = len(x); idx0 = np.arange(n); rs = []
    for _ in range(reps):
        starts = RNG.integers(0, n - block + 1, int(np.ceil(n / block)))
        ii = np.concatenate([idx0[s:s + block] for s in starts])[:n]
        rs.append(np.corrcoef(x[ii], y[ii])[0, 1])
    return [round(float(np.percentile(rs, 2.5)), 3), round(float(np.percentile(rs, 97.5)), 3)]
ok = np.isfinite(oa) & np.isfinite(sa)
RES["smap_r_ci95_block_bootstrap"] = mbb_r(oa[ok], sa[ok])
okn = ok & ~((years == 2024) & (mon == 8)); RES["smap_r_ci95_excl_aug2024"] = mbb_r(oa[okn], sa[okn])
okw = ok & ~np.isin(mon, [12, 1, 2]); RES["smap_r_excl_decfeb"] = round(float(pearsonr(oa[okw], sa[okw])[0]), 3)
RES["smap_spearman_regional"] = round(float(spearmanr(oa[ok], sa[ok])[0]), 3)
r1 = np.corrcoef(oa[ok][1:], oa[ok][:-1])[0, 1]; r2 = np.corrcoef(sa[ok][1:], sa[ok][:-1])[0, 1]
neff = ok.sum() * (1 - r1 * r2) / (1 + r1 * r2); r = pearsonr(oa[ok], sa[ok])[0]
from scipy.stats import t as tdist
tt = r * np.sqrt((neff - 2) / (1 - r ** 2)); RES["smap_r_p_effective_n"] = dict(n_eff=round(float(neff), 1), p=float(2 * tdist.sf(abs(tt), neff - 2)))

# trends: low-slope cells
Xl = X[:, low]; Al = Xl - DYN.climatology(Xl, mon)[mon - 1]
slope_c, p_c = DYN.sen_mk(Al, t)
pv = p_c[np.isfinite(p_c)]; order = np.sort(pv); m = len(order)
crit = order[order <= (np.arange(1, m + 1) / m) * 0.05]; thr = crit.max() if crit.size else 0.0
sig = np.isfinite(p_c) & (p_c <= thr)
RES["trend"] = dict(cells=int(np.isfinite(p_c).sum()), share_p05=round(float(np.mean(p_c[np.isfinite(p_c)] < 0.05)), 3),
                    share_fdr05=round(float(np.mean(sig[np.isfinite(p_c)])), 3), fdr_p_threshold=float(thr),
                    share_fdr_wetting=round(float(np.mean((sig & (slope_c > 0))[np.isfinite(p_c)])), 3),
                    share_fdr_drying=round(float(np.mean((sig & (slope_c < 0))[np.isfinite(p_c)])), 3),
                    median_slope=round(float(np.nanmedian(slope_c)), 4))
Gl = Gx[:, low]; Agl = Gl - DYN.climatology(Gl, mon)[mon - 1]
sg, pg = DYN.sen_mk(Agl, t)
up = np.isfinite(pg) & (pg < 0.05) & (sg > 0); stable = np.isfinite(pg) & (pg >= 0.05)
# block bootstrap over 11 km blocks for the difference in median OPTRAM slope
rr, cc = np.unravel_index(pix[low], (H, Wd)); blk = (rr // 44) * 1000 + (cc // 44); ub = np.unique(blk)
diffs = []
for _ in range(500):
    sel = np.isin(blk, RNG.choice(ub, ub.size, replace=True))
    diffs.append(np.nanmedian(slope_c[sel & up]) - np.nanmedian(slope_c[sel & stable]))
RES["trend_by_ndvi_trend"] = dict(cells_ndvi_rising=int(up.sum()), cells_ndvi_stable=int(stable.sum()),
                                  optram_slope_ndvi_rising=round(float(np.nanmedian(slope_c[up])), 4),
                                  optram_slope_ndvi_stable=round(float(np.nanmedian(slope_c[stable])), 4),
                                  difference_ci95=[round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)])
# 2019-2024 trends per cell
k24 = years <= 2024
s24, p24 = DYN.sen_mk(Al[k24], t[k24])
RES["trend_2019_2024"] = dict(share_p05=round(float(np.mean(p24[np.isfinite(p24)] < 0.05)), 3), median_slope=round(float(np.nanmedian(s24)), 4))
reg = np.nanmedian(Xl, 1); ra = reg - DYN.climatology(reg[:, None], mon)[mon - 1, 0]
okr = np.isfinite(ra)
RES["regional_trend"] = dict(all=round(float(theilslopes(ra[okr], t[okr])[0]), 4),
                             to_2024=round(float(theilslopes(ra[okr & k24], t[okr & k24])[0]), 4))
v = ra[okr]; n = v.size
U = np.array([np.sum(np.sign(v[:k, None] - v[None, k:])) for k in range(1, n)]); kk = int(np.argmax(np.abs(U))) + 1
Kst = np.abs(U).max(); RES["pettitt"] = dict(after=f"{years[okr][kk-1]}-{mon[okr][kk-1]:02d}", p=float(2 * np.exp(-6 * Kst ** 2 / (n ** 3 + n ** 2))))
RES["annual_mean_anomaly"] = {int(y): round(float(np.nanmean(ra[years == y])), 3) for y in np.unique(years)}

# retention uncertainty and SMAP retention (regional series, per year)
def reg_retention(series):
    Cr = np.array([np.nanmean(series[mon == m]) for m in range(1, 13)]); Wb = np.median(np.sort(Cr)[:4]); out = {}
    for y in np.unique(years):
        idx = np.where((years == y) & np.isin(mon, [7, 8, 9]))[0]
        if idx.size < 3 or idx[-1] + 1 >= T: continue
        p = idx[np.nanargmax(series[idx])]
        if series[p] - Wb < 1e-6: continue
        out[int(y)] = round(float((series[p + 1] - Wb) / (series[p] - Wb)), 3)
    return out
sreg = np.nanmean(Sx[:, low], 1)
RES["retention_regional_by_year"] = dict(optram=reg_retention(reg), smap=reg_retention(sreg))
_, nev = None, None
Cl = DYN.climatology(Xl, mon); Cd = np.where(np.isfinite(Cl), Cl, np.inf); dr = np.argsort(Cd, 0)[:4] + 1
in_dry = np.zeros_like(Xl, bool)
for j in range(4): in_dry |= mon[:, None] == dr[j]
Wb = np.nanmedian(np.where(in_dry, Xl, np.nan), 0)
yrs = np.unique(years); meds = []
for _ in range(300):
    ys = RNG.choice(yrs, yrs.size, replace=True)
    Rs = []
    for y in ys:
        sub = (years == y)
        r_, _n = DYN.retention(Xl[sub], years[sub], mon[sub], Wb)
        Rs.append(r_)
    meds.append(np.nanmedian(np.nanmedian(np.vstack(Rs), 0)))
RES["retention_median_ci95_year_bootstrap"] = [round(float(np.percentile(meds, 2.5)), 3), round(float(np.percentile(meds, 97.5)), 3)]

# valid fraction by month (clear-sky sampling)
RES["valid_cell_fraction_by_month_low_slope"] = {int(m): round(float(np.mean(np.isfinite(Xl[mon == m]))), 3) for m in range(1, 13)}

# rasters for figures
def to_map(v, sel=None):
    out = np.full(H * Wd, np.nan, "float32")
    if sel is None: out[pix] = v
    else: out[pix[sel]] = v
    return out.reshape(H, Wd)
DYN.write(OUT / "ndvi_record_mean.tif", to_map(Nm), prof)
DYN.write(OUT / "winter_excess_vs_mayjun.tif", to_map(ex_mj), prof)
DYN.write(OUT / "winter_caution_flag.tif", to_map(((Nm >= 0.30)).astype("float32")), prof)
DYN.write(OUT / "trend_fdr_significant.tif", to_map(np.where(np.isfinite(p_c), sig.astype("float32"), np.nan), low), prof)
DYN.write(OUT / "trend_sen_low_slope.tif", to_map(slope_c, low), prof)
Cs = DYN.climatology(Wseas[:, low], mon)
DYN.write(OUT / "winter_excess_season_edges.tif", to_map(np.nanmean(Cs[[11, 0]], 0) - np.nanmean(Cs[[4, 5]], 0), low), prof)
np.savez_compressed(OUT / "regional_series_variants.npz", years=years, mon=mon,
                    **{k.replace(" ", "_").replace(".", "").replace("(", "").replace(")", ""): np.nanmedian(v[:, low], 1) for k, v in VAR.items()},
                    original=np.nanmedian(Xl, 1), smap=sreg)
json.dump(RES, open(OUT / "revision_results.json", "w"), indent=1, default=float)
print(json.dumps({k: RES[k] for k in ["edges", "headline_variants", "trend", "trend_by_ndvi_trend", "regional_trend", "pettitt",
                                      "smap_r_ci95_block_bootstrap", "smap_r_ci95_excl_aug2024", "smap_r_excl_decfeb",
                                      "smap_r_p_effective_n", "retention_median_ci95_year_bootstrap", "retention_regional_by_year",
                                      "bare_all_low_slope", "veg_ge030_low_slope", "share_cellmonths_clipped", "share_cells_flagged",
                                      "trend_2019_2024"]}, indent=1, default=float))
