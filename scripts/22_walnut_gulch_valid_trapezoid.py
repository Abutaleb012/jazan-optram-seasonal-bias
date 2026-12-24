"""Walnut Gulch with valid trapezoids, standard skill metrics and the darkening test (reply to round-4 reviews).

E  Edge sets fitted to the Walnut Gulch samples, each checked for wet > dry over NDVI 0 to the 99th percentile:
     L0  pooled linear on all bins (the set used before; degenerate below NDVI 0.09)
     L1  pooled linear on bins with NDVI >= 0.10 only
     X   pooled exponential, STR = a exp(b NDVI), fitted to the log of the bin percentiles (the edge form that
         Dong et al. 2026 found best for grassland with NDVI; their adaptive sliding window is not reimplemented)
     P   per-composite linear edges, one pair per year-month composite (the per-image practice)
     J   the Jazan pooled edges (external)
S  Station skill on single clear scenes: W converted to soil moisture with theta = q1 + W (q99 - q1) of each
   station's daily record; r, RMSE, ubRMSE and bias, with 30-day block-bootstrap intervals for r; winter residual.
   Leave-one-year-out (LOYO) season-specific edges: fitted without the year being predicted.
D  Darkening at the fixed points: equal-sun month pairs, a local BRDF fit (view-angle variation within point-months,
   as script 18) and the global-coefficient prediction, by NDVI class.
Usage: python 22_walnut_gulch_valid_trapezoid.py --gee <dir> --insitu <csv> --out <dir>
"""
import argparse, glob, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import theilslopes

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("gee", "insitu", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args(); G, OUT = Path(a.gee), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(22); RES = {}
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))] if v.size else [None, None]
WINTER = [11, 12, 1, 2]
JZ = dict(kind="lin", dry=(0.215, 1.763), wet=(0.788, 4.013))


def bins_of(d, lo=0.02, hi=0.80, w=0.02, minc=150, pl=5, ph=95):
    e = np.arange(lo, hi + 1e-9, w); out = []
    for l, h in zip(e[:-1], e[1:]):
        s = d["str"][(d.ndvi >= l) & (d.ndvi < h)].to_numpy()
        if s.size >= minc: out.append(((l + h) / 2, np.percentile(s, pl), np.percentile(s, ph)))
    return np.array(out)


def fit_lin(d, **k):
    b = bins_of(d, **k)
    if len(b) < 5: return None
    ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
    return dict(kind="lin", dry=(float(di), float(ds)), wet=(float(wi), float(ws)), nmax=float(b[-1, 0]), nmin=float(b[0, 0]))


def fit_exp(d, **k):
    b = bins_of(d, **k)
    if len(b) < 5: return None
    ds, di, *_ = theilslopes(np.log(b[:, 1]), b[:, 0]); ws, wi, *_ = theilslopes(np.log(b[:, 2]), b[:, 0])
    return dict(kind="exp", dry=(float(np.exp(di)), float(ds)), wet=(float(np.exp(wi)), float(ws)), nmax=float(b[-1, 0]))


def edge(e, n, which):
    p, q = e[which]
    return p * np.exp(q * n) if e["kind"] == "exp" else p + q * n


def W(e, n, s):
    d, w = edge(e, n, "dry"), edge(e, n, "wet")
    out = np.clip((s - d) / (w - d), 0, 1); out = np.where(w > d, out, np.nan); return out


def validity(e, nmax):
    g = np.linspace(0, nmax, 200); gap = edge(e, g, "wet") - edge(e, g, "dry")
    bad = g[gap <= 0]
    return dict(min_gap=r3(gap.min()), invalid_below=r3(bad.max()) if bad.size else None)


# ------------------------------------------------------------------ E edges
smp = pd.read_csv(next(iter(glob.glob(str(G / "wg_optram_edge_samples_*.csv")))))
smp = smp[np.isfinite(smp.ndvi) & np.isfinite(smp["str"]) & smp.ndvi.between(-0.2, 1) & (smp["str"] > 0)]
n99 = float(np.percentile(smp.ndvi, 99))
E = {"L0": fit_lin(smp), "L1": fit_lin(smp, lo=0.10), "X": fit_exp(smp)}
for k, nm in [("winter", smp.month.isin(WINTER)), ("nonwinter", ~smp.month.isin(WINTER))]:
    E[f"L1_{k}"] = fit_lin(smp[nm], lo=0.10); E[f"X_{k}"] = fit_exp(smp[nm])
P = {}
for (y, m), g in smp.groupby(["year", "month"]):
    e = fit_lin(g, lo=0.06, w=0.04, minc=25)
    if e and validity(e, min(n99, e["nmax"]))["invalid_below"] is None: P[(y, m)] = e
RES["E_edges"] = {k: dict(**{kk: (list(np.round(v, 4)) if isinstance(v, tuple) else v) for kk, v in e.items()},
                          validity=validity(e, n99)) for k, e in E.items() if e}
RES["E_edges"]["J"] = dict(**JZ, validity=validity(JZ, n99))
RES["E_per_composite"] = dict(valid=len(P), composites=int(smp.groupby(["year", "month"]).ngroups),
                              dry_slope_median=r3(np.median([e["dry"][1] for e in P.values()])),
                              wet_slope_median=r3(np.median([e["wet"][1] for e in P.values()])))
RES["ndvi_p99"] = r3(n99)
at = lambda e, n, w: edge(e, n, w)
RES["E_tilt_L1"] = {f"dry_at_{n}": r3(at(E["L1_winter"], n, "dry") - at(E["L1_nonwinter"], n, "dry")) for n in (0.10, 0.25, 0.40)}
RES["E_tilt_X"] = {f"dry_at_{n}": r3(at(E["X_winter"], n, "dry") - at(E["X_nonwinter"], n, "dry")) for n in (0.05, 0.25, 0.40)}

# ------------------------------------------------------------------ S station skill on single scenes
pf = next(iter(glob.glob(str(G / "wg_scene_points_*.csv"))))
df = pd.read_csv(pf).dropna(subset=["B12"])
num = ["sza", "saa", "vza12", "vaa12", "B4", "B8", "B8A", "B11", "B12", "B12_toa", "cs_cdf", "ndvi_med"]
df = df.groupby(["pid", "date"]).agg({**{c: "mean" for c in num}, "stratum": "first"}).reset_index()
df = df[(df.cs_cdf >= 0.60) & df.B12.between(0.01, 1) & (df.B8 > 0.01) & (df.B4 > 0.005)].copy()
df["ndvi"] = (df.B8 - df.B4) / (df.B8 + df.B4); df["str"] = (1 - df.B12) ** 2 / (2 * df.B12)
df["date"] = pd.to_datetime(df.date); df["month"] = df.date.dt.month; df["year"] = df.date.dt.year
ins = pd.read_csv(a.insitu, parse_dates=["date"]).set_index("date")
COL = {"scan2026": "scan2026_sm5_pct", "crn53132": "crn53132_sm5_pct"}


def wvar(name, s):
    if name in ("L0", "L1", "X", "J"): return W(E[name] if name != "J" else JZ, s.ndvi, s["str"])
    if name in ("L1_season", "X_season"):
        b = name.split("_")[0]
        return np.where(s.month.isin(WINTER), W(E[f"{b}_winter"], s.ndvi, s["str"]), W(E[f"{b}_nonwinter"], s.ndvi, s["str"]))
    if name == "P":
        return np.array([W(P[(y, m)], n, t) if (y, m) in P else np.nan for y, m, n, t in zip(s.year, s.month, s.ndvi, s["str"])])


def skill(w, sm, dates, months, q1, q99):
    ok = np.isfinite(w) & np.isfinite(sm); w, sm, dates, months = w[ok], sm[ok], dates[ok], months[ok]
    th = q1 + w * (q99 - q1); err = th - sm
    blk = ((dates - dates.min()).dt.days // 30).to_numpy(); ub = np.unique(blk)
    rb = []
    for _ in range(1000):
        ii = np.concatenate([np.flatnonzero(blk == b) for b in RNG.choice(ub, ub.size)])
        rb.append(np.corrcoef(w[ii], sm[ii])[0, 1])
    nw = ~np.isin(months, WINTER); b1, b0 = np.polyfit(sm[nw], w[nw], 1); res = w - (b0 + b1 * sm)
    dj = np.isin(months, [12, 1]); wb = []
    for _ in range(1000):
        ii = np.concatenate([np.flatnonzero(blk == b) for b in RNG.choice(ub, ub.size)])
        nwi = ii[nw[ii]]; c1, c0 = np.polyfit(sm[nwi], w[nwi], 1); dji = ii[dj[ii]]
        wb.append(np.mean(w[dji] - (c0 + c1 * sm[dji])) if dji.size else np.nan)
    return dict(winter_residual_ci=ci(wb), n=int(ok.sum()), r=r3(np.corrcoef(w, sm)[0, 1]), r_ci=ci(rb), rmse=r3(np.sqrt(np.mean(err ** 2))),
                ubrmse=r3(np.sqrt(np.mean((err - err.mean()) ** 2))), bias=r3(err.mean()),
                winter_residual=r3(res[np.isin(months, [12, 1])].mean()))


S = {}
for sid, col in COL.items():
    s = df[df.pid == sid].copy(); s["sm"] = s.date.map(ins[col]); s = s.dropna(subset=["sm"])
    q1, q99 = np.nanpercentile(ins[col], [1, 99]); S[sid] = dict(theta_range=[r3(q1), r3(q99)], scenes=int(len(s)))
    for v in ("L0", "L1", "X", "P", "J", "L1_season", "X_season"):
        S[sid][v] = skill(np.asarray(wvar(v, s), float), s.sm.to_numpy(), s.date, s.month.to_numpy(), q1, q99)
    # leave-one-year-out season-specific edges (L1 form)
    w_loyo = np.full(len(s), np.nan)
    for y in sorted(s.year.unique()):
        tr = smp[smp.year != y]
        ew, en = fit_lin(tr[tr.month.isin(WINTER)], lo=0.10), fit_lin(tr[~tr.month.isin(WINTER)], lo=0.10)
        m = (s.year == y).to_numpy()
        w_loyo[m] = np.where(s.month[m].isin(WINTER), W(ew, s.ndvi[m], s["str"][m]), W(en, s.ndvi[m], s["str"][m]))
    S[sid]["L1_season_LOYO"] = skill(w_loyo, s.sm.to_numpy(), s.date, s.month.to_numpy(), q1, q99)
    w_loyo = np.full(len(s), np.nan)
    for y in sorted(s.year.unique()):
        tr = smp[smp.year != y]; ew, en = fit_exp(tr[tr.month.isin(WINTER)]), fit_exp(tr[~tr.month.isin(WINTER)])
        m = (s.year == y).to_numpy()
        w_loyo[m] = np.where(s.month[m].isin(WINTER), W(ew, s.ndvi[m], s["str"][m]), W(en, s.ndvi[m], s["str"][m]))
    S[sid]["X_season_LOYO"] = skill(w_loyo, s.sm.to_numpy(), s.date, s.month.to_numpy(), q1, q99)
    S[sid]["STR_only"] = dict(r=r3(np.corrcoef(s["str"], s.sm)[0, 1]))
RES["S_station_skill"] = S

# ------------------------------------------------------------------ D darkening at the fixed points
pts = df[df.stratum != "station"].copy()
sz = pts.groupby("month").sza.median().round(1).to_dict(); RES["D_median_sza_by_month"] = sz
pairs = [(2, 10), (3, 9), (1, 11)]
D = {"equal_sun_pairs": {}}
for m1, m2 in pairs:
    g = pts[pts.month.isin([m1, m2])].groupby(["stratum", "pid", "month"])[["B4", "B8", "B12"]].median().unstack("month").dropna()
    row = {"sza": [sz.get(m1), sz.get(m2)]}
    for st_, h in g.groupby(level="stratum"):
        row[st_] = {b: r3((h[(b, m1)] / h[(b, m2)] - 1).median()) for b in ("B4", "B8", "B12")}
    D["equal_sun_pairs"][f"{m1}_vs_{m2}"] = row


def kernels(sza, vza, raa):
    ts, tv, phi = np.radians(sza), np.radians(vza), np.radians(raa)
    cxi = np.cos(ts) * np.cos(tv) + np.sin(ts) * np.sin(tv) * np.cos(phi); xi = np.arccos(np.clip(cxi, -1, 1))
    kvol = ((np.pi / 2 - xi) * cxi + np.sin(xi)) / (np.cos(ts) + np.cos(tv)) - np.pi / 4
    tsp, tvp = np.arctan(np.tan(ts)), np.arctan(np.tan(tv)); cxp = np.cos(tsp) * np.cos(tvp) + np.sin(tsp) * np.sin(tvp) * np.cos(phi)
    Dd = np.sqrt(np.tan(tsp) ** 2 + np.tan(tvp) ** 2 - 2 * np.tan(tsp) * np.tan(tvp) * np.cos(phi)); sec = 1 / np.cos(tsp) + 1 / np.cos(tvp)
    ct = np.clip(2 * np.sqrt(Dd ** 2 + (np.tan(tsp) * np.tan(tvp) * np.sin(phi)) ** 2) / sec, -1, 1); t = np.arccos(ct)
    O = (t - np.sin(t) * np.cos(t)) * sec / np.pi
    return kvol, O - sec + 0.5 * (1 + cxp) / np.cos(tsp) / np.cos(tvp)


COEF = {"B4": (0.1690, 0.0227, 0.0574), "B8": (0.3093, 0.0330, 0.1535), "B12": (0.2658, 0.0387, 0.0639)}
raa = np.abs(pts.saa - pts.vaa12) % 360; raa = np.where(raa > 180, 360 - raa, raa)
pts["kv"], pts["kg"] = kernels(pts.sza.to_numpy(), pts.vza12.to_numpy(), raa)
pts["ym"] = pts.date.dt.strftime("%Y-%m"); pts["gn"] = pts.groupby(["pid", "ym"]).B12.transform("size")
F = pts[pts.gn >= 3].copy()
for c in ("kv", "kg"): F[c + "_d"] = F[c] - F.groupby(["pid", "ym"])[c].transform("mean")
for b in ("B4", "B8", "B12"): F[b + "_d"] = F[b] / F.groupby(["pid", "ym"])[b].transform("mean") - 1
zdj = float(pts[pts.month.isin([12, 1])].sza.median()); zmj = float(pts[pts.month.isin([5, 6])].sza.median())
def rel(av, ag, z): kv, kg = kernels(np.asarray(z, float), 0.0, 0.0); return 1 + av * kv + ag * kg
D["local_brdf"] = {"sza_DJ": r3(zdj), "sza_MJ": r3(zmj), "sd_kv_within": r3(F.kv_d.std()), "sd_kg_within": r3(F.kg_d.std())}
for st_, sub in F.groupby("stratum"):
    row = {}
    for b in ("B4", "B8", "B12"):
        X = sub[["kv_d", "kg_d"]].to_numpy(); y = sub[b + "_d"].to_numpy(); ok = np.isfinite(y) & (np.abs(y) < 0.5)
        c, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None); fi, fg, fv = COEF[b]
        row[b] = dict(fvol=r3(c[0]), fgeo=r3(c[1]), pred_local=r3(rel(c[0], c[1], zdj) / rel(c[0], c[1], zmj) - 1),
                      pred_global=r3(rel(fv / fi, fg / fi, zdj) / rel(fv / fi, fg / fi, zmj) - 1))
    D["local_brdf"][st_] = row
RES["D_darkening"] = D

json.dump(RES, open(OUT / "walnut_gulch_valid_trapezoid.json", "w"), indent=1)
print(json.dumps(RES, indent=1))
