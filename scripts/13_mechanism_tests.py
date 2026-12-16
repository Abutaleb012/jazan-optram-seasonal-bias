"""Mechanism tests for the winter darkening of Sentinel-2 B12 (answers to the second review round).

Uses the per-scene point sample (720 points in six strata, 2023-2025, 20 m Sentinel-2 L2A).

A  BRDF prediction: RossThick-LiSparse-Reciprocal kernels with the HLS v2.0 global coefficients
   (Roy et al. 2016, 2017; HLS User Guide v2.0, Table 4) give the reflectance change expected from the
   change in solar zenith angle alone, per band, at nadir view.
B  Spectral shape: observed Dec-Jan vs May-Jun change in B4, B8 and B12, per stratum, against A.
   Illumination and shadowing darken all bands; leaf or soil water darkens mainly the SWIR.
C  Dose-response: month-by-month B12 change (relative to May-Jun, per point) against the month's
   solar zenith angle, and the "equal-sun" month pairs (same SZA, different season).
D  Solar-angle normalisation: every scene's B4, B8 and B12 multiplied by the c-factor that moves it
   to a fixed SZA (nadir view), then NDVI, STR and OPTRAM W (pooled edges) recomputed; Dec-Jan minus
   May-Jun excess per stratum before and after, with point-bootstrap 95% intervals.
E  View angle: within-season, within-point regression of log B12 on the view zenith angle.

Usage: python 13_mechanism_tests.py --scenes <jazan_scene_points_20230101_20260101.csv> --out <dir>
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scenes", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sza-ref", type=float, default=30.0)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(13)
RES = {}

# HLS v2.0 Table 4: fiso, fgeo, fvol
COEF = {"B4": (0.1690, 0.0227, 0.0574), "B8": (0.3093, 0.0330, 0.1535), "B12": (0.2658, 0.0387, 0.0639)}
DRY = (0.215, 1.763); WET = (0.788, 4.013)        # pooled OPTRAM edges of the paper (intercept, slope)


def kernels(sza, vza, raa):
    """Ross-Thick and Li-Sparse-Reciprocal kernels (MODIS MCD43 form, h/b = 2, b/r = 1). Angles in degrees."""
    ts, tv, phi = np.radians(sza), np.radians(vza), np.radians(raa)
    cxi = np.cos(ts) * np.cos(tv) + np.sin(ts) * np.sin(tv) * np.cos(phi)
    xi = np.arccos(np.clip(cxi, -1, 1))
    kvol = ((np.pi / 2 - xi) * cxi + np.sin(xi)) / (np.cos(ts) + np.cos(tv)) - np.pi / 4
    tsp, tvp = np.arctan(np.tan(ts)), np.arctan(np.tan(tv))          # b/r = 1
    cxp = np.cos(tsp) * np.cos(tvp) + np.sin(tsp) * np.sin(tvp) * np.cos(phi)
    D = np.sqrt(np.tan(tsp) ** 2 + np.tan(tvp) ** 2 - 2 * np.tan(tsp) * np.tan(tvp) * np.cos(phi))
    sec = 1 / np.cos(tsp) + 1 / np.cos(tvp)
    ct = np.clip(2 * np.sqrt(D ** 2 + (np.tan(tsp) * np.tan(tvp) * np.sin(phi)) ** 2) / sec, -1, 1)   # h/b = 2
    t = np.arccos(ct)
    O = (t - np.sin(t) * np.cos(t)) * sec / np.pi
    kgeo = O - sec + 0.5 * (1 + cxp) / np.cos(tsp) / np.cos(tvp)
    return kvol, kgeo


def brdf(band, sza, vza=0.0, raa=0.0):
    fi, fg, fv = COEF[band]
    kv, kg = kernels(np.asarray(sza, float), vza, raa)
    return fi + fv * kv + fg * kg


def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)


# ------------------------------------------------------------------ A  model prediction
A = {}
for b in COEF:
    A[b] = {f"R_sza{s}": r3(brdf(b, s)) for s in (10, 19, 30, 44, 50)}
    A[b]["change_19_to_44"] = r3(brdf(b, 44) / brdf(b, 19) - 1)
RES["A_brdf_prediction_nadir"] = A

# ------------------------------------------------------------------ data
df = pd.read_csv(a.scenes)
df = df[(df.cs_cdf >= 0.60) & (df.B12 > 0.01) & (df.B12 < 1) & (df.B8 > 0.01) & (df.B4 > 0.005) & df.ndvi.between(-0.2, 1)].copy()
df["month"] = pd.to_datetime(df.date).dt.month
df["season"] = np.select([df.month.isin([12, 1]), df.month.isin([5, 6])], ["DJ", "MJ"], "other")
STRATA = ["bare_flat", "cropland", "sparse_flat", "north_slope", "south_slope", "veg_flat"]
RES["n_scenes_after_filter"] = int(len(df)); RES["n_points"] = int(df.pid.nunique())


def w_of(ndvi, str_):
    d = DRY[0] + DRY[1] * ndvi; w = WET[0] + WET[1] * ndvi
    return np.clip((str_ - d) / (w - d), 0, 1)


def str_of(b12): return (1 - b12) ** 2 / (2 * b12)


# ------------------------------------------------------------------ D  normalise to a fixed SZA
for b in COEF:
    df[b + "_n"] = df[b] * brdf(b, a.sza_ref) / brdf(b, df.sza.to_numpy())
df["ndvi_n"] = (df.B8_n - df.B4_n) / (df.B8_n + df.B4_n)
df["W"] = w_of(df.ndvi, df["str"])
df["W_n"] = w_of(df.ndvi_n, str_of(df.B12_n))

# per point, per season medians
pm = df[df.season != "other"].groupby(["stratum", "pid", "season"]).agg(
    B4=("B4", "median"), B8=("B8", "median"), B12=("B12", "median"), sza=("sza", "median"),
    W=("W", "median"), W_n=("W_n", "median"), B12_n=("B12_n", "median"), n=("B12", "size")).unstack("season")
pm = pm[(pm[("n", "DJ")] >= 5) & (pm[("n", "MJ")] >= 5)]


def boot_med(v, reps=2000):
    v = np.asarray(v); v = v[np.isfinite(v)]
    if v.size < 10: return [None, None]
    bs = np.median(v[RNG.integers(0, v.size, (reps, v.size))], 1)
    return [r3(np.percentile(bs, 2.5)), r3(np.percentile(bs, 97.5))]


B, D = {}, {}
for st in STRATA:
    g = pm.loc[st]
    sz_dj, sz_mj = np.median(g[("sza", "DJ")]), np.median(g[("sza", "MJ")])
    row = dict(points=int(len(g)), sza_DJ=r3(sz_dj), sza_MJ=r3(sz_mj))
    for b in COEF:
        rel = g[(b, "DJ")] / g[(b, "MJ")] - 1
        row[f"{b}_obs"] = r3(np.median(rel)); row[f"{b}_obs_ci"] = boot_med(rel)
        row[f"{b}_brdf"] = r3(brdf(b, sz_dj) / brdf(b, sz_mj) - 1)
    # shading index: share of the B12 change that is shared with NIR (1 = all bands alike)
    row["B12_minus_B8_obs"] = r3(row["B12_obs"] - row["B8_obs"])
    B[st] = row
    ex = g[("W", "DJ")] - g[("W", "MJ")]; exn = g[("W_n", "DJ")] - g[("W_n", "MJ")]
    D[st] = dict(points=int(len(g)), excess=r3(np.median(ex)), excess_ci=boot_med(ex),
                 excess_sza_normalised=r3(np.median(exn)), excess_sza_normalised_ci=boot_med(exn),
                 share_removed=r3(1 - np.median(exn) / np.median(ex)) if abs(np.median(ex)) > 0.01 else None,
                 B12_change_after=r3(np.median(g[("B12_n", "DJ")] / g[("B12_n", "MJ")] - 1)))
# vegetated minus bare contrast, paired bootstrap over points within each stratum
def contrast(col_dj, col_mj, reps=2000):
    v = (pm.loc["veg_flat"][(col_dj, "DJ")] - pm.loc["veg_flat"][(col_mj, "MJ")]).to_numpy()
    b = (pm.loc["bare_flat"][(col_dj, "DJ")] - pm.loc["bare_flat"][(col_mj, "MJ")]).to_numpy()
    est = np.median(v) - np.median(b)
    bs = [np.median(v[RNG.integers(0, v.size, v.size)]) - np.median(b[RNG.integers(0, b.size, b.size)]) for _ in range(reps)]
    return dict(estimate=r3(est), ci=[r3(np.percentile(bs, 2.5)), r3(np.percentile(bs, 97.5))])
D["veg_minus_bare_original"] = contrast("W", "W")
D["veg_minus_bare_sza_normalised"] = contrast("W_n", "W_n")
D["sza_ref"] = a.sza_ref
RES["B_spectral_shape"] = B; RES["D_sza_normalisation"] = D

# ------------------------------------------------------------------ C  dose-response by month
mj_ref = df[df.season == "MJ"].groupby("pid").B12.median()
df["b12_rel"] = df.B12 / df.pid.map(mj_ref) - 1
mon = df.groupby(["stratum", "month"]).agg(sza=("sza", "median"), b12_rel=("b12_rel", "median"), n=("B12", "size")).reset_index()
mon["brdf_rel"] = brdf("B12", mon.sza.to_numpy()) / brdf("B12", np.median(df[df.season == "MJ"].sza)) - 1
mon.round(4).to_csv(OUT / "b12_monthly_dose_response.csv", index=False)
C = {}
for st in STRATA:
    g = mon[mon.stratum == st].set_index("month")
    slope = np.polyfit(g.sza, g.b12_rel, 1)[0] * 10
    # equal-sun pairs: months whose median SZA differ by < 3 degrees but lie in different seasons
    pairs = []
    for m1, m2 in [(2, 10), (3, 9), (4, 8), (11, 1)]:
        if m1 in g.index and m2 in g.index:
            pairs.append(dict(months=f"{m1} vs {m2}", sza=[r3(g.sza[m1]), r3(g.sza[m2])],
                              b12_rel=[r3(g.b12_rel[m1]), r3(g.b12_rel[m2])]))
    C[st] = dict(slope_per_10deg=r3(slope), r_sza=r3(np.corrcoef(g.sza, g.b12_rel)[0, 1]),
                 r_brdf=r3(np.corrcoef(g.brdf_rel, g.b12_rel)[0, 1]),
                 brdf_slope_per_10deg=r3(np.polyfit(g.sza, g.brdf_rel, 1)[0] * 10), equal_sun_pairs=pairs)
RES["C_dose_response"] = C

# ------------------------------------------------------------------ E  view angle within season
E = {}
for st in STRATA:
    row = {}
    for s in ("DJ", "MJ"):
        g = df[(df.stratum == st) & (df.season == s)].copy()
        g["lb"] = np.log(g.B12) - g.groupby("pid").B12.transform(lambda v: np.log(v).mean())
        g["vz"] = g.vza12 - g.groupby("pid").vza12.transform("mean")
        g["sz"] = g.sza - g.groupby("pid").sza.transform("mean")
        Xm = np.column_stack([g.vz, g.sz]); ok = np.all(np.isfinite(Xm), 1) & np.isfinite(g.lb)
        coef, *_ = np.linalg.lstsq(Xm[ok], g.lb[ok], rcond=None)
        row[s] = dict(scenes=int(ok.sum()), vza_range=[r3(g.vza12.min()), r3(g.vza12.max())],
                      pct_per_deg_vza=r3(100 * coef[0]), pct_per_deg_sza_within=r3(100 * coef[1]))
    E[st] = row
RES["E_view_angle"] = E

json.dump(RES, open(OUT / "mechanism_tests.json", "w"), indent=1)
print(json.dumps({k: RES[k] for k in ("A_brdf_prediction_nadir", "B_spectral_shape", "D_sza_normalisation")}, indent=1))
print(json.dumps(RES["C_dose_response"], indent=0)[:3000]); print(json.dumps(RES["E_view_angle"]))

# ------------------------------------------------------------------ F  decomposition of the Dec-Jan minus May-Jun change in W
# per point: change from B12 alone (NDVI held at May-Jun) and from NDVI alone (B12 held at May-Jun),
# and the same for September (equal-or-higher sun than March, after the summer rains)
df["S"] = np.select([df.month.isin([12, 1]), df.month.isin([5, 6]), df.month == 9, df.month == 3], ["DJ", "MJ", "SEP", "MAR"], "x")
q = df[df.S != "x"].groupby(["stratum", "pid", "S"]).agg(ndvi=("ndvi", "median"), b12=("B12", "median"),
                                                       sza=("sza", "median"), n=("B12", "size")).unstack("S")
F = {}
for st in STRATA:
    g = q.loc[st].dropna()
    n0, b0 = g[("ndvi", "MJ")], g[("b12", "MJ")]
    w00 = w_of(n0, str_of(b0))
    row = dict(points=int(len(g)))
    for s in ("DJ", "SEP", "MAR"):
        n1, b1 = g[("ndvi", s)], g[("b12", s)]
        row[s] = dict(sza=r3(np.median(g[("sza", s)])), ndvi=r3(np.median(n1)), b12_rel=r3(np.median(b1 / b0 - 1)),
                      dW_total=r3(np.median(w_of(n1, str_of(b1)) - w00)),
                      dW_b12_only=r3(np.median(w_of(n0, str_of(b1)) - w00)),
                      dW_ndvi_only=r3(np.median(w_of(n1, str_of(b0)) - w00)))
    row["ndvi_MJ"] = r3(np.median(n0))
    F[st] = row
RES["F_decomposition"] = F
json.dump(RES, open(OUT / "mechanism_tests.json", "w"), indent=1)
for k, v in F.items(): print(k, json.dumps(v))
