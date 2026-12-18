"""Third review round: analyses of the Earth Engine exports made for this round.

T1  Level-1C (top of atmosphere) against Level-2A (surface) B12, Dec-Jan against May-Jun and March against
    September, at the 720 fixed points (per stratum) and on the 250 m grid (low-slope cells, by NDVI class).
    If TOA B12 darkens as much as surface B12, the darkening is not produced by the atmospheric correction.
T2  Canopy water: NDMI = (B8A - B11) / (B8A + B11) and the B11 and B12 changes against the NIR change,
    per stratum, Dec-Jan against May-Jun and in the equal-sun pair March against September.
T3  Local BRDF fit per stratum: within point-month groups, the scene-to-scene variation of B4, B8 and B12
    with the RossThick-LiSparse kernels (driven by view zenith and relative azimuth) gives fvol/fiso and
    fgeo/fiso; the fitted model then predicts the Dec-Jan / May-Jun change from the sun angle alone.
    Point-bootstrap intervals.
T4  Sentinel-1 descending orbit (~06:00 local) against ascending (~18:00): VV and VH change Dec-Jan minus
    May-Jun and Aug minus May-Jun by NDVI class on low-slope cells; winter/August ratios with 5 km block
    bootstrap intervals, beside the OPTRAM ratios.

Usage: python 18_round3_exports.py --points2 <scene points2 csv> --toa <b12 toa vs sr tif>
       --s1desc <dir> --s1asc <dir> --mech <mechanism_arrays.npz> --ndvi <ndvi_record_mean.tif>
       --slope <slope.tif> --out <dir>
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("points2", "toa", "s1desc", "s1asc", "mech", "ndvi", "slope", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(18); RES = {}
REPS = 1000


def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]


def boot_med(v, reps=REPS):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return ci([np.median(RNG.choice(v, v.size)) for _ in range(reps)]) if v.size > 2 else [None, None]


COEF = {"B4": (0.1690, 0.0227, 0.0574), "B8": (0.3093, 0.0330, 0.1535), "B12": (0.2658, 0.0387, 0.0639)}
DRY = (0.215, 1.763); WET = (0.788, 4.013)
STRATA = ["bare_flat", "sparse_flat", "cropland", "veg_flat", "north_slope", "south_slope"]


def kernels(sza, vza, raa):
    ts, tv, phi = np.radians(sza), np.radians(vza), np.radians(raa)
    cxi = np.cos(ts) * np.cos(tv) + np.sin(ts) * np.sin(tv) * np.cos(phi)
    xi = np.arccos(np.clip(cxi, -1, 1))
    kvol = ((np.pi / 2 - xi) * cxi + np.sin(xi)) / (np.cos(ts) + np.cos(tv)) - np.pi / 4
    tsp, tvp = np.arctan(np.tan(ts)), np.arctan(np.tan(tv))
    cxp = np.cos(tsp) * np.cos(tvp) + np.sin(tsp) * np.sin(tvp) * np.cos(phi)
    D = np.sqrt(np.tan(tsp) ** 2 + np.tan(tvp) ** 2 - 2 * np.tan(tsp) * np.tan(tvp) * np.cos(phi))
    sec = 1 / np.cos(tsp) + 1 / np.cos(tvp)
    ct = np.clip(2 * np.sqrt(D ** 2 + (np.tan(tsp) * np.tan(tvp) * np.sin(phi)) ** 2) / sec, -1, 1)
    t = np.arccos(ct)
    O = (t - np.sin(t) * np.cos(t)) * sec / np.pi
    kgeo = O - sec + 0.5 * (1 + cxp) / np.cos(tsp) / np.cos(tvp)
    return kvol, kgeo


def rel_model(av, ag, sza):                  # reflectance at nadir relative to fiso
    kv, kg = kernels(np.asarray(sza, float), 0.0, 0.0)
    return 1 + av * kv + ag * kg


# ================================================================== fixed points
df = pd.read_csv(a.points2)
RES["rows_raw"] = int(len(df))
df = df[(df.cs_cdf >= 0.60) & df.B12.between(0.01, 1) & df.B12_toa.between(0.01, 1) & (df.B8 > 0.01) & (df.B4 > 0.005)
        & df.B11.between(0.01, 1) & (df.B8A > 0.01)].copy()
df["ndvi"] = (df.B8 - df.B4) / (df.B8 + df.B4)
df = df[df.ndvi.between(-0.2, 1)]
df["ndmi"] = (df.B8A - df.B11) / (df.B8A + df.B11)
df["str"] = (1 - df.B12) ** 2 / (2 * df.B12)
d_ = DRY[0] + DRY[1] * df.ndvi; w_ = WET[0] + WET[1] * df.ndvi
df["W"] = np.clip((df["str"] - d_) / (w_ - d_), 0, 1)
df["month"] = pd.to_datetime(df.date).dt.month
df["ym"] = df.date.str[:7]
df["S"] = np.select([df.month.isin([12, 1]), df.month.isin([5, 6]), df.month == 3, df.month == 9], ["DJ", "MJ", "MAR", "SEP"], "x")
RES["rows_after_filter"] = int(len(df)); RES["points"] = int(df.pid.nunique())
RES["filter"] = "cs_cdf >= 0.60; 0.01 <= B12, B12_toa, B11 <= 1; B8, B8A > 0.01; B4 > 0.005; -0.2 <= NDVI <= 1"

cols = ["B4", "B8", "B8A", "B11", "B12", "B12_toa", "ndvi", "ndmi", "W", "sza"]
pm = df[df.S != "x"].groupby(["stratum", "pid", "S"])[cols].median()
pm["n"] = df[df.S != "x"].groupby(["stratum", "pid", "S"]).size()
pm = pm.unstack("S")


def pair(s1, s2):
    ok = (pm[("n", s1)] >= 3) & (pm[("n", s2)] >= 3)
    return pm[ok]


T1, T2 = {}, {}
for st in STRATA:
    T1[st], T2[st] = {}, {}
    for s1, s2, lab in [("DJ", "MJ", "DecJan_vs_MayJun"), ("MAR", "SEP", "March_vs_September")]:
        g = pair(s1, s2); g = g[g.index.get_level_values("stratum") == st]
        if len(g) < 5: continue
        rel = lambda b: (g[(b, s1)] / g[(b, s2)] - 1).to_numpy()
        sr, toa = rel("B12"), rel("B12_toa")
        atm = (g[("B12", s1)] / g[("B12_toa", s1)]) / (g[("B12", s2)] / g[("B12_toa", s2)]) - 1
        T1[st][lab] = dict(points=int(len(g)), sza=[r3(np.median(g[("sza", s1)])), r3(np.median(g[("sza", s2)]))],
                           B12_surface_change=r3(np.median(sr)), B12_surface_ci=boot_med(sr),
                           B12_toa_change=r3(np.median(toa)), B12_toa_ci=boot_med(toa),
                           surface_over_toa_ratio_change=r3(np.median(atm)), surface_over_toa_ci=boot_med(atm.to_numpy()))
        dn = (g[("ndmi", s1)] - g[("ndmi", s2)]).to_numpy()
        dW = (g[("W", s1)] - g[("W", s2)]).to_numpy()
        swir_nir12 = ((g[("B12", s1)] / g[("B8A", s1)]) / (g[("B12", s2)] / g[("B8A", s2)]) - 1).to_numpy()
        swir_nir11 = ((g[("B11", s1)] / g[("B8A", s1)]) / (g[("B11", s2)] / g[("B8A", s2)]) - 1).to_numpy()
        T2[st][lab] = dict(points=int(len(g)),
                           NDMI=[r3(np.median(g[("ndmi", s2)])), r3(np.median(g[("ndmi", s1)]))],
                           NDMI_change=r3(np.median(dn)), NDMI_change_ci=boot_med(dn),
                           B8A_change=r3(np.median(rel("B8A"))), B11_change=r3(np.median(rel("B11"))),
                           B12_change=r3(np.median(rel("B12"))),
                           B12_over_B8A_change=r3(np.median(swir_nir12)), B12_over_B8A_ci=boot_med(swir_nir12),
                           B11_over_B8A_change=r3(np.median(swir_nir11)),
                           W_change=r3(np.median(dW)),
                           r_points_NDMI_change_vs_W_change=r3(np.corrcoef(dn, dW)[0, 1]) if len(g) > 8 else None)
RES["T1_toa_vs_surface_points"] = T1
RES["T2_canopy_water_points"] = T2

# T2b: within vegetated points, does the winter excess remain where NDMI did not rise?
g = pair("DJ", "MJ"); g = g[g.index.get_level_values("stratum").isin(["veg_flat", "cropland"])]
dn = (g[("ndmi", "DJ")] - g[("ndmi", "MJ")]).to_numpy(); dW = (g[("W", "DJ")] - g[("W", "MJ")]).to_numpy()
q = np.median(dn)
RES["T2b_vegetated_split_by_NDMI_change"] = dict(
    points=int(len(g)), split_at=r3(q),
    W_excess_low_NDMI_rise=r3(np.median(dW[dn <= q])), W_excess_low_ci=boot_med(dW[dn <= q]),
    W_excess_high_NDMI_rise=r3(np.median(dW[dn > q])), W_excess_high_ci=boot_med(dW[dn > q]),
    points_with_NDMI_fall=int((dn < 0).sum()), W_excess_where_NDMI_fell=r3(np.median(dW[dn < 0])) if (dn < 0).sum() > 3 else None)

# ================================================================== T3 local BRDF fit
raa = np.abs(df.saa - df.vaa12) % 360; raa = np.where(raa > 180, 360 - raa, raa)
kv, kg = kernels(df.sza.to_numpy(), df.vza12.to_numpy(), raa)
df["kv"], df["kg"] = kv, kg
grp = df.groupby(["pid", "ym"])
df["gn"] = grp.B12.transform("size")
F = df[df.gn >= 3].copy()
for c in ["kv", "kg"]: F[c + "_d"] = F[c] - F.groupby(["pid", "ym"])[c].transform("mean")
for b in ["B4", "B8", "B12"]: F[b + "_d"] = F[b] / F.groupby(["pid", "ym"])[b].transform("mean") - 1
RES["T3_input"] = dict(scenes=int(len(F)), groups=int(F.groupby(["pid", "ym"]).ngroups),
                       vza_range=[r3(F.vza12.min()), r3(F.vza12.max())], raa_range=[r3(raa.min()), r3(raa.max())],
                       sd_kv_within=r3(F.kv_d.std()), sd_kg_within=r3(F.kg_d.std()))


def fit_k(sub, b):
    X = sub[["kv_d", "kg_d"]].to_numpy(); y = sub[b + "_d"].to_numpy()
    ok = np.isfinite(y) & np.all(np.isfinite(X), 1) & (np.abs(y) < 0.5)
    X, y = X[ok], y[ok]
    if len(y) < 30: return None
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


T3 = {}
smed = df[df.S.isin(["DJ", "MJ"])].groupby(["stratum", "S"]).sza.median()
for st in STRATA:
    sub = F[F.stratum == st]
    if sub.empty: continue
    pids = sub.pid.unique(); byp = {p: sub[sub.pid == p] for p in pids}
    zdj, zmj = smed[(st, "DJ")], smed[(st, "MJ")]
    row = dict(points=int(len(pids)), scenes=int(len(sub)), sza_DJ=r3(zdj), sza_MJ=r3(zmj))
    for b in ["B4", "B8", "B12"]:
        c = fit_k(sub, b)
        if c is None: continue
        pred = rel_model(c[0], c[1], zdj) / rel_model(c[0], c[1], zmj) - 1
        bs, bp = [], []
        for _ in range(300):
            s = pd.concat([byp[p] for p in RNG.choice(pids, pids.size)])
            cb = fit_k(s, b)
            if cb is None: continue
            bs.append(cb); bp.append(rel_model(cb[0], cb[1], zdj) / rel_model(cb[0], cb[1], zmj) - 1)
        bs = np.array(bs)
        fi, fg, fv = COEF[b]
        hls = rel_model(fv / fi, fg / fi, zdj) / rel_model(fv / fi, fg / fi, zmj) - 1
        row[b] = dict(fvol_over_fiso=r3(c[0]), fvol_ci=ci(bs[:, 0]), fgeo_over_fiso=r3(c[1]), fgeo_ci=ci(bs[:, 1]),
                      predicted_DJ_vs_MJ=r3(pred), predicted_ci=ci(bp),
                      hls_fvol_over_fiso=r3(fv / fi), hls_fgeo_over_fiso=r3(fg / fi), hls_predicted_DJ_vs_MJ=r3(hls))
    g = pair("DJ", "MJ"); g = g[g.index.get_level_values("stratum") == st]
    for b in ["B4", "B8", "B12"]:
        if b in row: row[b]["observed_DJ_vs_MJ"] = r3(np.median(g[(b, "DJ")] / g[(b, "MJ")] - 1))
    T3[st] = row
RES["T3_local_brdf_fit"] = T3

# ================================================================== T1 on the 250 m grid
with rasterio.open(a.toa) as s: TB = s.read().astype("float32"); names = list(s.descriptions)
with rasterio.open(a.ndvi) as s: NDV = s.read(1).astype("float32")
with rasterio.open(a.slope) as s: SL = s.read(1).astype("float32")
TB[TB <= 0] = np.nan
B = {n: TB[i] for i, n in enumerate(names)}
low = (SL <= 8) & np.isfinite(NDV)
NCL = [(-1, 0.10, "< 0.10"), (0.10, 0.15, "0.10-0.15"), (0.15, 0.30, "0.15-0.30"), (0.30, 0.50, "0.30-0.50"), (0.50, 2, "> 0.50")]
T1g = {}
for lo, hi, lab in NCL:
    m = low & (NDV >= lo) & (NDV < hi)
    row = {}
    for s1, s2, nm in [("DJ", "MJ", "DecJan_vs_MayJun"), ("MAR", "SEP", "March_vs_September")]:
        sr = B[f"sr_{s1}"][m] / B[f"sr_{s2}"][m] - 1; toa = B[f"toa_{s1}"][m] / B[f"toa_{s2}"][m] - 1
        ok = np.isfinite(sr) & np.isfinite(toa)
        row[nm] = dict(cells=int(ok.sum()), B12_surface_change=r3(np.median(sr[ok])), B12_toa_change=r3(np.median(toa[ok])),
                       r_cells=r3(np.corrcoef(sr[ok], toa[ok])[0, 1]))
    T1g[lab] = row
RES["T1_toa_vs_surface_grid_low_slope"] = T1g

# ================================================================== T4 Sentinel-1 descending vs ascending
Z = np.load(a.mech, allow_pickle=True)
pix, Nm, lowc, Wd = Z["pix"], Z["Nm"], Z["low"], int(Z["Wd"])
ex_w, ex_a = Z["ex_w"], Z["ex_a"]


def s1_stack(d, orbit):
    VV = np.full((12, pix.size), np.nan, "float32"); VH = VV.copy(); NS = {}
    for m in range(1, 13):
        with rasterio.open(Path(d) / f"jazan_s1_{orbit}_month{m:02d}_2019_2026.tif") as s:
            b = s.read().astype("float32"); b[b <= -9990] = np.nan
        VV[m - 1] = b[0].ravel()[pix]; VH[m - 1] = b[1].ravel()[pix]; NS[m] = int(np.nanmax(b[2]))
    return VV, VH, NS


def dj_mj_aug(Cm):
    mj = np.nanmean(Cm[[4, 5]], 0)
    return np.nanmean(Cm[[11, 0]], 0) - mj, Cm[7] - mj


rr, cc = np.divmod(pix, Wd); blk = (rr // 20) * 10000 + (cc // 20)
T4 = {}
S1 = {}
for orb, d in [("ascending", a.s1asc), ("descending", a.s1desc)]:
    VV, VH, NS = s1_stack(d, orb)
    S1[orb] = dict(VV=VV, VH=VH)
    T4.setdefault("images_per_calendar_month", {})[orb] = NS
for lo, hi, lab in NCL:
    row = {}
    m0 = lowc & (Nm >= lo) & (Nm < hi)
    for orb in ("ascending", "descending"):
        vw, va = dj_mj_aug(S1[orb]["VV"]); hw, ha = dj_mj_aug(S1[orb]["VH"])
        m = m0 & np.isfinite(vw) & np.isfinite(va)
        ub = np.unique(blk[m]); groups = {b: np.flatnonzero(m & (blk == b)) for b in ub}
        est = np.median(vw[m]) / np.median(va[m]); bs, bw = [], []
        for _ in range(500):
            ii = np.concatenate([groups[b] for b in RNG.choice(ub, ub.size)])
            bs.append(np.median(vw[ii]) / np.median(va[ii])); bw.append(np.median(vw[ii]))
        row[orb] = dict(cells=int(m.sum()), blocks=int(ub.size),
                        VV_DJ_minus_MJ_db=r3(np.median(vw[m])), VV_DJ_ci=ci(bw), VV_Aug_minus_MJ_db=r3(np.median(va[m])),
                        VH_DJ_minus_MJ_db=r3(np.nanmedian(hw[m])), VH_Aug_minus_MJ_db=r3(np.nanmedian(ha[m])),
                        winter_august_ratio=r3(est), ratio_ci=ci(bs))
    vwd, _ = dj_mj_aug(S1["descending"]["VV"]); vwa, _ = dj_mj_aug(S1["ascending"]["VV"])
    m = m0 & np.isfinite(vwd) & np.isfinite(vwa) & np.isfinite(ex_w)
    dd = vwd - vwa
    ub = np.unique(blk[m]); groups = {b: np.flatnonzero(m & (blk == b)) for b in ub}
    bd = [np.median(dd[np.concatenate([groups[b] for b in RNG.choice(ub, ub.size)])]) for _ in range(500)]
    row["descending_minus_ascending_DJ_change_db"] = r3(np.median(dd[m])); row["desc_minus_asc_ci"] = ci(bd)
    row["r_cells_optram_excess_vs_desc_VV_DJ"] = r3(np.corrcoef(ex_w[m], vwd[m])[0, 1])
    row["optram_DJ_minus_MJ"] = r3(np.median(ex_w[m]))
    T4[lab] = row
# seasonal cycle (low slope, vegetated) for a figure
veg = lowc & (Nm >= 0.30)
T4["vv_cycle_vegetated_low_slope_db"] = {orb: [r3(np.nanmedian(S1[orb]["VV"][k][veg])) for k in range(12)] for orb in S1}
T4["vv_cycle_bare_low_slope_db"] = {orb: [r3(np.nanmedian(S1[orb]["VV"][k][lowc & (Nm < 0.10)])) for k in range(12)] for orb in S1}
RES["T4_sentinel1_descending"] = T4

json.dump(RES, open(OUT / "round3_exports.json", "w"), indent=1)
print(json.dumps(RES, indent=1))
