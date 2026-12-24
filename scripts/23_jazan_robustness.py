"""Jazan robustness for the round-4 reviews.

A  Out-of-sample season-specific edges at the 720 fixed points: (i) leave-one-year-out, edges fitted within each
   stratum on the other years and applied to the held-out year; (ii) spatial hold-out, edges fitted on a random half
   of the points of each stratum and applied to the other half (50 splits).
B  Operational baselines on the 250 m record (W computed from monthly 250 m NDVI and STR, as for the approximate
   variants): pooled linear (published), pooled exponential (the aOPTRAM edge form; Dong et al. 2026), per-composite
   linear edges (one pair per year-month, the per-image practice), and class-specific pooled edges (fitted separately
   on cells of each record-mean NDVI class). Metrics as Table 8.
C  Sensitivity: dry-edge tilt to percentiles, bin width and the winter definition; regional winter excess to the
   reference months, the vegetated threshold and the valid-fraction threshold; fixed-point results to the
   Cloud Score+ threshold and the compositing statistic.
Usage: python 23_jazan_robustness.py --gee <base exports> --strdir <dir with jazan_str_monthly_*> --src <static>
       --samples <edge samples csv> --scenes <scene points csv> --rev <revision dir> --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("gee", "strdir", "src", "samples", "scenes", "rev", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(23); RES = {}
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]
WINTER = [11, 12, 1, 2]
P = json.load(open(HERE.parent / "params" / "optram_edges_pooled.json"))["pooled"]
POOL = dict(kind="lin", dry=(P["dry_intercept"], P["dry_slope"]), wet=(P["wet_intercept"], P["wet_slope"]))


def bins_of(d, lo=0.02, hi=0.80, w=0.02, minc=200, pl=5, ph=95):
    e = np.arange(lo, hi + 1e-9, w); out = []
    for l, h in zip(e[:-1], e[1:]):
        s = d["str"][(d.ndvi >= l) & (d.ndvi < h)]
        s = s.to_numpy() if hasattr(s, "to_numpy") else s
        if s.size >= minc: out.append(((l + h) / 2, np.percentile(s, pl), np.percentile(s, ph)))
    return np.array(out)


def fit(d, kind="lin", **k):
    b = bins_of(d, **k)
    if len(b) < 5: return None
    if kind == "exp":
        ds, di, *_ = theilslopes(np.log(b[:, 1]), b[:, 0]); ws, wi, *_ = theilslopes(np.log(b[:, 2]), b[:, 0])
        return dict(kind="exp", dry=(float(np.exp(di)), float(ds)), wet=(float(np.exp(wi)), float(ws)))
    ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
    return dict(kind="lin", dry=(float(di), float(ds)), wet=(float(wi), float(ws)))


def edge(e, n, which):
    p, q = e[which]; return p * np.exp(q * n) if e["kind"] == "exp" else p + q * n


def W(e, n, s):
    d, w = edge(e, n, "dry"), edge(e, n, "wet"); return np.where(w > d, np.clip((s - d) / (w - d), 0, 1), np.nan)


# ================================================================== A fixed points, out of sample
sc = pd.read_csv(a.scenes)
if "ndvi" not in sc: sc["ndvi"] = (sc.B8 - sc.B4) / (sc.B8 + sc.B4)
if "str" not in sc: sc["str"] = (1 - sc.B12) ** 2 / (2 * sc.B12)
base = (sc.B12 > 0.01) & (sc.B12 < 1) & (sc.B8 > 0.01) & (sc.B4 > 0.005) & sc.ndvi.between(-0.2, 1)
dt = pd.to_datetime(sc.date); sc["month"] = dt.dt.month; sc["year"] = dt.dt.year
sc["S"] = np.select([sc.month.isin([12, 1]), sc.month.isin([5, 6])], ["DJ", "MJ"], "x")
sc0 = sc[base & (sc.cs_cdf >= 0.60)].copy()
STRATA = ["bare_flat", "cropland", "sparse_flat", "north_slope", "south_slope", "veg_flat"]


def strat_season_W(train, test):
    out = pd.Series(np.nan, index=test.index)
    for st, g in test.groupby("stratum"):
        tr = train[train.stratum == st]; nmax = float(min(0.80, tr.ndvi.quantile(0.99))); wtr = tr.month.isin(WINTER)
        ew, en = fit(tr[wtr], minc=60, hi=nmax), fit(tr[~wtr], minc=60, hi=nmax)
        if ew is None or en is None: continue
        wt = g.month.isin(WINTER); out.loc[g.index] = np.where(wt, W(ew, g.ndvi, g["str"]), W(en, g.ndvi, g["str"]))
    return out


def excess_by_stratum(df, col):
    pm = df[df.S != "x"].groupby(["stratum", "pid", "S"])[col].median().unstack("S")
    return {st: r3(np.nanmedian(pm.loc[st]["DJ"] - pm.loc[st]["MJ"])) for st in STRATA if st in pm.index.get_level_values(0)}


sc0["W_pool"] = W(POOL, sc0.ndvi, sc0["str"])
sc0["W_in"] = strat_season_W(sc0, sc0)
loyo = pd.Series(np.nan, index=sc0.index)
for y in sorted(sc0.year.unique()):
    te = sc0[sc0.year == y]; loyo.loc[te.index] = strat_season_W(sc0[sc0.year != y], te)
sc0["W_loyo"] = loyo
A = {"pooled": excess_by_stratum(sc0, "W_pool"), "season_within_strata_in_sample": excess_by_stratum(sc0, "W_in"),
     "season_within_strata_leave_one_year_out": excess_by_stratum(sc0, "W_loyo")}
spl = {st: [] for st in STRATA}
pids = sc0.groupby("stratum").pid.unique()
for k in range(50):
    tr_ids = set(np.concatenate([RNG.choice(p, len(p) // 2, replace=False) for p in pids]))
    tr, te = sc0[sc0.pid.isin(tr_ids)], sc0[~sc0.pid.isin(tr_ids)].copy()
    te["Wh"] = strat_season_W(tr, te); e = excess_by_stratum(te, "Wh")
    for st in STRATA: spl[st].append(e.get(st, np.nan))
A["season_within_strata_spatial_holdout_median"] = {st: r3(np.nanmedian(v)) for st, v in spl.items()}
A["season_within_strata_spatial_holdout_range"] = {st: ci(v) for st, v in spl.items()}
RES["A_out_of_sample_points"] = A
print("A", json.dumps(A))

# ================================================================== B regional baselines (250 m)
G = Path(a.gee)
W0, months, _ = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif"))
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months)
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months)
S, sm_, _ = DYN.read_stack(str(Path(a.strdir) / "jazan_str_monthly_*.tif")); S = DYN.align(S, sm_, months)
with rasterio.open(Path(a.src) / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
with rasterio.open(Path(a.src) / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
pix = np.flatnonzero(np.isfinite(el).ravel()); fl = lambda X: X.reshape(X.shape[0], -1)[:, pix]
W0, V, N, S = fl(W0), fl(V), fl(N), fl(S)
mon = np.array([m for _, m in months]); yr = np.array([y for y, _ in months]); slp = sl.ravel()[pix]
Z = np.load(Path(a.rev) / "regional_series_variants.npz"); zm = Z["mon"]; assert np.all(zm == mon)
def zan(x): c = np.array([np.nanmean(x[zm == k]) for k in range(1, 13)]); return x - c[zm - 1]
sa = zan(Z["smap"]); n_ = len(sa)


def metrics(Wx, ok, veg_thr=0.30, ref=(5, 6), low_thr=8):
    Wx = np.where(ok, Wx, np.nan); low = slp <= low_thr
    Nm = np.nanmean(DYN.climatology(np.where(ok, N, np.nan), mon), 0)
    C = DYN.climatology(Wx, mon); ex = np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[r - 1 for r in ref]], 0)
    veg, bare = low & (Nm >= veg_thr), low & (Nm < 0.10)
    return dict(excess_veg=r3(np.nanmedian(ex[veg])), excess_bare=r3(np.nanmedian(ex[bare])), C=C, low=low)


def rsmap(Wx, ok):
    x = zan(np.nanmedian(np.where(ok, Wx, np.nan)[:, slp <= 8], 1)); k = np.isfinite(x) & np.isfinite(sa)
    return x


def paired(x1, x0):
    def rr(ii, x): k = np.isfinite(x[ii]) & np.isfinite(sa[ii]); return np.corrcoef(x[ii][k], sa[ii][k])[0, 1]
    idx = np.arange(n_); ds = []
    for _ in range(2000):
        st = RNG.integers(0, n_ - 11, int(np.ceil(n_ / 12))); ii = np.concatenate([np.arange(q, q + 12) for q in st])[:n_]
        ds.append(rr(ii, x1) - rr(ii, x0))
    return r3(rr(idx, x1)), r3(rr(idx, x1) - rr(idx, x0)), ci(ds)


ok = V >= 0.5
smp = pd.read_csv(a.samples); smp = smp[np.isfinite(smp.ndvi) & np.isfinite(smp["str"]) & (smp["str"] > 0) & smp.ndvi.between(-0.2, 1)]
EX = fit(smp, kind="exp")
PC = {}
for (y, m), g in smp.groupby(["year", "month"]):
    e = fit(g, minc=25, w=0.04, lo=0.02)
    if e is not None and np.all(edge(e, np.linspace(0, 0.8, 50), "wet") > edge(e, np.linspace(0, 0.8, 50), "dry")): PC[(y, m)] = e
Nm_all = np.nanmean(DYN.climatology(np.where(ok, N, np.nan), mon), 0)
cls = np.digitize(Nm_all, [0.10, 0.15, 0.30])
CS = {}
for c in range(4):
    cells = np.flatnonzero((cls == c) & (slp <= 8))
    cells = RNG.choice(cells, min(cells.size, 4000), replace=False)
    nn, ss = N[:, cells][ok[:, cells]], S[:, cells][ok[:, cells]]
    k_ = np.isfinite(nn) & np.isfinite(ss) & (ss > 0); CS[c] = fit(pd.DataFrame({"ndvi": nn[k_], "str": ss[k_]}), minc=200)
variants = {"pooled_exact_20m": W0,
            "pooled_linear_250m": W(POOL, N, S),
            "pooled_exponential": W(EX, N, S),
            "per_composite_linear": np.stack([W(PC[(y, m)], N[i], S[i]) if (y, m) in PC else np.full(N.shape[1], np.nan)
                                              for i, (y, m) in enumerate(zip(yr, mon))]),
            "class_specific_pooled": np.select([cls == c for c in range(4)], [W(CS[c], N, S) if CS[c] else np.nan for c in range(4)], np.nan)}
B = {"per_composite_valid": f"{len(PC)} of {len(set(zip(yr, mon)))}",
     "class_edges": {int(c): ({k: list(np.round(v, 3)) for k, v in e.items() if k != "kind"} if e else None) for c, e in CS.items()},
     "exponential_edges": {k: list(np.round(v, 3)) for k, v in EX.items() if k != "kind"}}
x0 = rsmap(W0, ok)
for nm, X in variants.items():
    m = metrics(X, ok); r1, dr, dci = paired(rsmap(X, ok), x0)
    Cl = m["C"][:, m["low"]]; okc = np.all(np.isfinite(Cl), 0)
    B[nm] = dict(excess_veg=m["excess_veg"], excess_bare=m["excess_bare"], r_smap=r1, delta_r=dr, delta_r_ci=dci,
                 peak_aug=r3(np.mean(np.argmax(Cl[:, okc], 0) == 7)))
RES["B_regional_baselines"] = B
print("B", json.dumps(B))

# ================================================================== C sensitivity
C = {"tilt_at_040": {}}
def tilt(df, wmonths, **k):
    ew, en = fit(df[df.month.isin(wmonths)], **k), fit(df[~df.month.isin(wmonths)], **k)
    return r3(edge(ew, 0.40, "dry") - edge(en, 0.40, "dry")) if ew and en else None
for lab, k in {"p5_95_w002": {}, "p2_98": dict(pl=2, ph=98), "p10_90": dict(pl=10, ph=90), "w001": dict(w=0.01, minc=100),
               "w004": dict(w=0.04, minc=400)}.items():
    C["tilt_at_040"][lab] = tilt(smp, WINTER, **k)
C["tilt_at_040"]["winter_DJF"] = tilt(smp, [12, 1, 2]); C["tilt_at_040"]["winter_DJ"] = tilt(smp, [12, 1])
C["regional_excess"] = {}
for lab, kw in {"MJ_ref_v030": {}, "AM_ref": dict(ref=(4, 5)), "MarOct_ref": dict(ref=tuple(range(3, 11))),
                "veg_025": dict(veg_thr=0.25), "veg_035": dict(veg_thr=0.35)}.items():
    m = metrics(W0, ok, **kw); C["regional_excess"][lab] = dict(veg=m["excess_veg"], bare=m["excess_bare"])
for thr in (0.3, 0.7):
    m = metrics(W0, V >= thr); C["regional_excess"][f"validfrac_{thr}"] = dict(veg=m["excess_veg"], bare=m["excess_bare"])
C["points"] = {}
for thr in (0.50, 0.60, 0.70):
    d = sc[base & (sc.cs_cdf >= thr)].copy(); d["W"] = W(POOL, d.ndvi, d["str"])
    for stat in ("median", "mean"):
        pm = d[d.S != "x"].groupby(["stratum", "pid", "S"])[["W", "B12", "B8"]].agg(stat).unstack("S")
        g = pm.loc["veg_flat"]; gb = pm.loc["bare_flat"]
        C["points"][f"cs{thr}_{stat}"] = dict(veg_excess=r3(np.nanmedian(g[("W", "DJ")] - g[("W", "MJ")])),
                                              bare_excess=r3(np.nanmedian(gb[("W", "DJ")] - gb[("W", "MJ")])),
                                              veg_B12=r3(np.nanmedian(g[("B12", "DJ")] / g[("B12", "MJ")] - 1)),
                                              veg_B8=r3(np.nanmedian(g[("B8", "DJ")] / g[("B8", "MJ")] - 1)))
RES["C_sensitivity"] = C
print("C", json.dumps(C))
json.dump(RES, open(OUT / "jazan_robustness.json", "w"), indent=1)
