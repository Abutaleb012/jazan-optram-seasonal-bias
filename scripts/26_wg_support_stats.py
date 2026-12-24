"""Walnut Gulch support statistics for the response letter: station NDVI range, wet-minus-dry gap of the exponential
and linear edges at station pixel-dates, number of 30-day blocks, and effective sample sizes of monthly correlations.
Usage: python 26_wg_support_stats.py  (run from the repository root; reads data/ and results/, writes results/walnut_gulch/wg_support_stats.json)
The Earth Engine monthly stacks (wg_*_monthly_*.tif) are needed for the monthly part; set WG_GEE to their folder."""
import os, json, glob, numpy as np, pandas as pd, rasterio
G = os.environ.get("WG_GEE", "exports/walnut_gulch_gee")
E = json.load(open("results/walnut_gulch/walnut_gulch_valid_trapezoid.json"))["E_edges"]
def ed(e, n):
    if e["kind"] == "exp": return e["dry"][0] * np.exp(e["dry"][1] * n), e["wet"][0] * np.exp(e["wet"][1] * n)
    return e["dry"][0] + e["dry"][1] * n, e["wet"][0] + e["wet"][1] * n
df = pd.read_csv("data/scenes/wg_scene_points_20190101_20261201_clear.csv.gz")
df = df.groupby(["pid", "date"]).agg({**{c: "mean" for c in ["B4", "B8", "B12", "cs_cdf"]}, "stratum": "first"}).reset_index()
df = df[(df.cs_cdf >= 0.6) & df.B12.between(0.01, 1) & (df.B8 > 0.01) & (df.B4 > 0.005)]
df["ndvi"] = (df.B8 - df.B4) / (df.B8 + df.B4); df["date"] = pd.to_datetime(df.date)
ins = pd.read_csv("data/insitu/walnut_gulch_insitu_daily_2019_2026.csv", parse_dates=["date"]).set_index("date")
ST = {"scan2026": (589807.9, 3512416.1, "scan2026_sm5_pct"), "crn53132": (547436.9, 3495100.2, "crn53132_sm5_pct")}
out = {}
for sid, (_, _, col) in ST.items():
    s = df[df.pid == sid].copy(); s["sm"] = s.date.map(ins[col]); s = s.dropna(subset=["sm"]); n = s.ndvi.to_numpy()
    o = {"scenes": len(s), "ndvi_p1_p99": [round(float(np.percentile(n, q)), 3) for q in (1, 99)], "ndvi_median": round(float(np.median(n)), 3),
         "blocks_30d": int(((s.date - s.date.min()).dt.days // 30).nunique())}
    for k in ("X", "L0"):
        d, w = ed(E[k], n); g = w - d
        o[k] = {"min_gap_station_range": round(float(g.min()), 3), "frac_gap_lt_0.3": round(float(np.mean(g < 0.3)), 3),
                "frac_gap_le_0": round(float(np.mean(g <= 0)), 3), "median_gap": round(float(np.median(g)), 3)}
    out[sid] = o
def neff(x, y):
    a = np.corrcoef(x[:-1], x[1:])[0, 1]; b = np.corrcoef(y[:-1], y[1:])[0, 1]; return round(len(x) * (1 - a * b) / (1 + a * b), 1)
if glob.glob(f"{G}/wg_ndvi_monthly_20??.tif"):
    def rd(p):
        A, nm = [], []
        for f in sorted(glob.glob(f"{G}/wg_{p}_monthly_20??.tif")):
            with rasterio.open(f) as r: x = r.read().astype("float32"); x[x <= -9990] = np.nan; A.append(x); nm += list(r.descriptions)
        return np.concatenate(A), nm
    N, names = rd("ndvi"); S, _ = rd("str"); V, _ = rd("validfrac"); N[V < 0.5] = np.nan; S[V < 0.5] = np.nan
    yr = np.array([int(x[1:5]) for x in names]); mon = np.array([int(x[6:8]) for x in names])
    i2 = ins.reset_index(); i2["y"], i2["m"] = i2.date.dt.year, i2.date.dt.month
    for sid, (x, y, col) in ST.items():
        c, r = int((x - 535900) / 100), int((3535500 - y) / 100)
        nn = N[:, r-1:r+2, c-1:c+2].reshape(len(mon), -1); ss = S[:, r-1:r+2, c-1:c+2].reshape(len(mon), -1)
        d, w = ed(E["X"], nn); Wm = np.nanmean(np.clip((ss - d) / (w - d), 0, 1), 1)
        g = i2.groupby(["y", "m"])[col].agg(["mean", "count"]); g = g[g["count"] >= 20]["mean"]
        dd = pd.DataFrame({"y": yr, "m": mon, "W": Wm}); dd["sm"] = [g.get(t, np.nan) for t in zip(dd.y, dd.m)]; dd = dd.dropna()
        an = dd.W - dd.groupby("m").W.transform("mean"); sa = dd.sm - dd.groupby("m").sm.transform("mean")
        out[sid].update(monthly_n=len(dd), monthly_neff_W_sm=neff(dd.W.to_numpy(), dd.sm.to_numpy()), monthly_anom_neff=neff(an.to_numpy(), sa.to_numpy()))
json.dump(out, open("results/walnut_gulch/wg_support_stats.json", "w"), indent=1); print(json.dumps(out, indent=1))
