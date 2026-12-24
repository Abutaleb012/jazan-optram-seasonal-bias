"""Second test area (Walnut Gulch / upper San Pedro, Arizona): the Jazan diagnostics with ground soil moisture.

A  Edges: pooled Theil-Sen edges (5th/95th STR percentiles in NDVI bins of 0.02) from the Walnut Gulch samples;
   winter (Nov-Feb) minus non-winter (Mar-Oct) dry and wet edges at NDVI 0.05 and 0.40, with year-bootstrap
   intervals and per winter.
B  Regional record (100 m): W from monthly NDVI and STR with the local pooled edges, with season-specific
   edges, and with non-winter edges; winter (Dec-Jan minus May-Jun) and August changes and their ratio by
   record-mean NDVI class on slopes of 8 deg or less; SMAP and CHIRPS on the same cells.
C  Ground truth: monthly 5 cm soil moisture at SCAN 2026 and USCRN 53132 against OPTRAM at the stations
   (monthly 100 m cell, and per scene from the point export when available): winter/August ratios, correlation,
   and the winter residual of a regression of W on soil moisture fitted outside Nov-Feb.
D  Fixed points (when the point export is available): B12 December-January vs May-June change by NDVI class,
   Level-1C vs Level-2A, NDMI, and the winter excess under pooled and season-specific edges.

Usage: python 20_walnut_gulch_analysis.py --gee <dir with wg_* exports> --insitu <daily csv> --out <dir>
"""
import argparse, glob, json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes, pearsonr

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--gee", required=True); ap.add_argument("--insitu", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
G, OUT = Path(a.gee), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20); RES = {}
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))] if v.size else [None, None]
STATIONS = {"scan2026": (589807.9, 3512416.1, "scan2026_sm5_pct"), "crn53132": (547436.9, 3495100.2, "crn53132_sm5_pct")}
NCL = [(-1, 0.15, "< 0.15"), (0.15, 0.25, "0.15-0.25"), (0.25, 0.40, "0.25-0.40"), (0.40, 2, ">= 0.40")]
WINTER = [11, 12, 1, 2]


def fit(d, minc=150, nmax=0.80):
    bins = np.arange(0.02, nmax + 1e-9, 0.02); b = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= minc: b.append(((lo + hi) / 2, np.percentile(s, 5), np.percentile(s, 95)))
    b = np.array(b)
    if len(b) < 6: return None
    ds, di, *_ = theilslopes(b[:, 1], b[:, 0]); ws, wi, *_ = theilslopes(b[:, 2], b[:, 0])
    return dict(dry_i=float(di), dry_s=float(ds), wet_i=float(wi), wet_s=float(ws), ndvi_max=float(b[-1, 0]), bins=int(len(b)))


def wfun(e, n, s):
    d = e["dry_i"] + e["dry_s"] * n; w = e["wet_i"] + e["wet_s"] * n
    return np.clip((s - d) / (w - d), 0, 1)


# ================================================================== A edges
smp = pd.read_csv(next(iter(glob.glob(str(G / "wg_optram_edge_samples_*.csv")))))
smp = smp[np.isfinite(smp.ndvi) & np.isfinite(smp["str"]) & smp.ndvi.between(-0.2, 1) & (smp["str"] > 0)]
E = {"pooled": fit(smp), "winter": fit(smp[smp.month.isin(WINTER)]), "non_winter": fit(smp[~smp.month.isin(WINTER)])}
E["by_month"] = {m: fit(smp[smp.month == m], minc=60) for m in range(1, 13)}
at = lambda e, n, k="dry": e[f"{k}_i"] + e[f"{k}_s"] * n
tilt = {}
for k in ("dry", "wet"):
    for n in (0.05, 0.40):
        est = at(E["winter"], n, k) - at(E["non_winter"], n, k); bs = []
        yrs = smp.year.unique()
        for _ in range(300):
            ys = RNG.choice(yrs, yrs.size); s = pd.concat([smp[smp.year == y] for y in ys])
            ew, en = fit(s[s.month.isin(WINTER)]), fit(s[~s.month.isin(WINTER)])
            if ew and en: bs.append(at(ew, n, k) - at(en, n, k))
        tilt[f"{k}_edge_winter_minus_nonwinter_at_{n}"] = dict(estimate=r3(est), ci95=ci(bs))
per_winter = {}
for y in sorted(smp.year.unique())[1:]:
    w = smp[((smp.year == y - 1) & smp.month.isin([11, 12])) | ((smp.year == y) & smp.month.isin([1, 2]))]
    nw = smp[(smp.year == y) & smp.month.between(3, 10)]
    ew, en = fit(w, minc=60), fit(nw, minc=60)
    if ew and en: per_winter[f"{y-1}/{y}"] = r3(at(ew, 0.40) - at(en, 0.40))
RES["A_edges"] = dict(edges={k: v for k, v in E.items() if k != "by_month"}, tilt=tilt, dry_tilt_at_040_per_winter=per_winter,
                      samples=int(len(smp)), ndvi_p99=r3(np.percentile(smp.ndvi, 99)))
json.dump({"pooled": E["pooled"], "winter": E["winter"], "non_winter": E["non_winter"], "by_month": E["by_month"]},
          open(OUT / "wg_edges.json", "w"), indent=1)
print("A", json.dumps(RES["A_edges"], indent=1))


# ================================================================== B regional record
def read_years(prod):
    arrs, names = [], []
    for f in sorted(glob.glob(str(G / f"wg_{prod}_monthly_20??.tif"))):
        with rasterio.open(f) as s:
            x = s.read().astype("float32"); x[x <= -9990] = np.nan; arrs.append(x); names += list(s.descriptions); prof = s.profile
    return np.concatenate(arrs), names, prof


N, names, prof = read_years("ndvi"); S, _, _ = read_years("str"); V, _, _ = read_years("validfrac")
ym = [tuple(map(int, re.match(r"m(\d{4})_(\d{2})", n).groups())) for n in names]
mon = np.array([m for _, m in ym]); yr = np.array([y for y, _ in ym])
T, H, Wd = N.shape
ok = V >= 0.5; N[~ok] = np.nan; S[~ok] = np.nan
with rasterio.open(G / "wg_static.tif") as s:
    st = {d: s.read(i + 1).astype("float32") for i, d in enumerate(s.descriptions)}
low = (st["slope"] <= 8) & (st["built_water_frac"] < 0.2)
Nm = np.nanmean(N, 0)
Wp = wfun(E["pooled"], N, S)
Ws = np.where(np.isin(mon, WINTER)[:, None, None], wfun(E["winter"], N, S), wfun(E["non_winter"], N, S))
Wn = wfun(E["non_winter"], N, S)


def clim(X): return np.stack([np.nanmean(X[mon == m], 0) for m in range(1, 13)])


def changes(C):
    mj = np.nanmean(C[[4, 5]], 0); return np.nanmean(C[[11, 0]], 0) - mj, C[7] - mj


B = {}
for nm, X in [("pooled", Wp), ("season_specific", Ws), ("non_winter_edges", Wn)]:
    w, au = changes(clim(X)); B[nm] = {}
    for lo, hi, lab in NCL:
        m = low & (Nm >= lo) & (Nm < hi) & np.isfinite(w) & np.isfinite(au)
        if m.sum() < 50: continue
        B[nm][lab] = dict(cells=int(m.sum()), winter=r3(np.median(w[m])), august=r3(np.median(au[m])),
                         ratio=r3(np.median(w[m]) / np.median(au[m])))
for prod in ("smap_sm_surface", "chirps_mm"):
    f = next(iter(glob.glob(str(G / f"wg_{prod}_monthly_*.tif"))), None)
    if f is None: continue
    with rasterio.open(f) as s:
        X = s.read().astype("float32"); X[X <= -9990] = np.nan
    w, au = changes(clim(X[:T]))
    B[prod] = dict(winter=r3(np.nanmedian(w[low])), august=r3(np.nanmedian(au[low])), ratio=r3(np.nanmedian(w[low]) / np.nanmedian(au[low])))
RES["B_regional"] = B
print("B", json.dumps(B, indent=1))

# ================================================================== C ground truth (monthly, at the stations' 100 m cells)
ins = pd.read_csv(a.insitu, parse_dates=["date"]); ins["y"], ins["m"] = ins.date.dt.year, ins.date.dt.month
tr = prof["transform"]; C = {}
for sid, (x, y, col) in STATIONS.items():
    c, r = int((x - tr.c) / tr.a), int((y - tr.f) / tr.e)
    sm = ins.groupby(["y", "m"])[col].agg(["mean", "count"]); sm = sm[sm["count"] >= 20]["mean"]
    df = pd.DataFrame({"y": yr, "m": mon, "ndvi": np.nanmean(N[:, r - 1:r + 2, c - 1:c + 2].reshape(T, -1), 1),
                       "W_pooled": np.nanmean(Wp[:, r - 1:r + 2, c - 1:c + 2].reshape(T, -1), 1),
                       "W_season": np.nanmean(Ws[:, r - 1:r + 2, c - 1:c + 2].reshape(T, -1), 1)})
    df["sm"] = [sm.get((yy, mm), np.nan) for yy, mm in zip(df.y, df.m)]
    df = df.dropna()
    row = dict(months=int(len(df)), ndvi_mean=r3(df.ndvi.mean()))
    cm = df.groupby("m")[["sm", "W_pooled", "W_season"]].mean()
    for k in ("sm", "W_pooled", "W_season"):
        mj = cm.loc[[5, 6], k].mean(); row[f"{k}_winter"] = r3(cm.loc[[12, 1], k].mean() - mj); row[f"{k}_aug"] = r3(cm.loc[8, k] - mj)
        row[f"{k}_ratio"] = r3((cm.loc[[12, 1], k].mean() - mj) / (cm.loc[8, k] - mj))
    for k in ("W_pooled", "W_season"):
        row[f"r_{k}_vs_sm"] = r3(pearsonr(df[k], df.sm)[0])
        nw = ~df.m.isin(WINTER); b1, b0 = np.polyfit(df.sm[nw], df[k][nw], 1)
        res = df[k] - (b0 + b1 * df.sm)
        row[f"{k}_winter_residual"] = r3(res[df.m.isin([12, 1])].mean()); row[f"{k}_nonwinter_residual_sd"] = r3(res[nw].std())
    C[sid] = row
RES["C_ground_truth_monthly"] = C
print("C", json.dumps(C, indent=1))

# ================================================================== D fixed points and per-scene station comparison
pf = next(iter(glob.glob(str(G / "wg_scene_points_*.csv"))), None)
if pf:
    df = pd.read_csv(pf).dropna(subset=["B12"])
    # a point covered by two overlapping tiles on one date appears twice: average those rows
    num = ["sza", "saa", "vza12", "vaa12", "B4", "B8", "B8A", "B11", "B12", "B12_toa", "cs_cdf", "ndvi_med"]
    df = df.groupby(["pid", "date"]).agg({**{c: "mean" for c in num}, "stratum": "first"}).reset_index()
    RES["D_rows_after_dedup"] = int(len(df))
    df = df[(df.cs_cdf >= 0.60) & df.B12.between(0.01, 1) & (df.B8 > 0.01) & (df.B4 > 0.005)].copy()
    df["ndvi"] = (df.B8 - df.B4) / (df.B8 + df.B4); df["str"] = (1 - df.B12) ** 2 / (2 * df.B12)
    df["month"] = pd.to_datetime(df.date).dt.month
    df["W"] = wfun(E["pooled"], df.ndvi, df["str"])
    df["Ws"] = np.where(df.month.isin(WINTER), wfun(E["winter"], df.ndvi, df["str"]), wfun(E["non_winter"], df.ndvi, df["str"]))
    df["S"] = np.select([df.month.isin([12, 1]), df.month.isin([5, 6])], ["DJ", "MJ"], "x")
    pts = df[df.stratum != "station"]
    pm = pts[pts.S != "x"].groupby(["stratum", "pid", "S"])[["B4", "B8", "B12", "B12_toa", "W", "Ws", "sza"]].median().unstack("S").dropna()
    D = {}
    for st_, g in pm.groupby(level="stratum"):
        rel = lambda b: (g[(b, "DJ")] / g[(b, "MJ")] - 1)
        D[st_] = dict(points=int(len(g)), B4=r3(rel("B4").median()), B8=r3(rel("B8").median()), B12=r3(rel("B12").median()),
                      B12_toa=r3(rel("B12_toa").median()), excess_pooled=r3((g[("W", "DJ")] - g[("W", "MJ")]).median()),
                      excess_season=r3((g[("Ws", "DJ")] - g[("Ws", "MJ")]).median()),
                      sza=[r3(g[("sza", "DJ")].median()), r3(g[("sza", "MJ")].median())])
    RES["D_fixed_points"] = D
    stn = df[df.stratum == "station"].copy(); stn["date"] = pd.to_datetime(stn.date)
    ins_d = ins.set_index("date")
    Ds = {}
    for sid, (_, _, col) in STATIONS.items():
        s = stn[stn.pid == sid].copy(); s["sm"] = s.date.map(ins_d[col]); s = s.dropna(subset=["sm", "W"])
        if len(s) < 30: continue
        row = dict(scenes=int(len(s)), r_W_pooled=r3(pearsonr(s.W, s.sm)[0]), r_W_season=r3(pearsonr(s.Ws, s.sm)[0]))
        nw = ~s.month.isin(WINTER)
        for k in ("W", "Ws"):
            b1, b0 = np.polyfit(s.sm[nw], s[k][nw], 1); res = s[k] - (b0 + b1 * s.sm)
            row[f"{k}_winter_residual"] = r3(res[s.month.isin([12, 1])].mean())
            row[f"{k}_winter_residual_ci"] = ci([res[s.month.isin([12, 1])].sample(frac=1, replace=True, random_state=i).mean() for i in range(1000)])
        Ds[sid] = row
    RES["D_station_scenes"] = Ds
    print("D", json.dumps({"D_fixed_points": RES["D_fixed_points"], "D_station_scenes": Ds}, indent=1))

json.dump(RES, open(OUT / "walnut_gulch_results.json", "w"), indent=1)
