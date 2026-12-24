"""Walnut Gulch: monthly station and regional results with the valid exponential edges (X) of script 22.
Usage: python 24_walnut_gulch_exp_monthly.py --gee <wg exports> --insitu <daily csv> --edges <script 22 json> --out <json>"""
import argparse, glob, json, re
import numpy as np, pandas as pd, rasterio
from scipy.stats import pearsonr
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--gee", "--insitu", "--edges", "--out")]
a = ap.parse_args()
E = json.load(open(a.edges))["E_edges"]
def wexp(e, n, s):
    d = e["dry"][0] * np.exp(e["dry"][1] * n); w = e["wet"][0] * np.exp(e["wet"][1] * n)
    return np.clip((s - d) / (w - d), 0, 1)
def rd(p):
    A, nm = [], []
    for f in sorted(glob.glob(f"{a.gee}/wg_{p}_monthly_20??.tif")):
        with rasterio.open(f) as s: x = s.read().astype("float32"); x[x <= -9990] = np.nan; A.append(x); nm += list(s.descriptions); pr = s.profile
    return np.concatenate(A), nm, pr
N, names, prof = rd("ndvi"); S, _, _ = rd("str"); V, _, _ = rd("validfrac")
ym = [tuple(map(int, re.match(r"m(\d{4})_(\d{2})", n).groups())) for n in names]
mon = np.array([m for _, m in ym]); yr = np.array([y for y, _ in ym]); T = len(mon)
N[V < 0.5] = np.nan; S[V < 0.5] = np.nan
W = {"X": wexp(E["X"], N, S),
     "X_season": np.where(np.isin(mon, [11, 12, 1, 2])[:, None, None], wexp(E["X_winter"], N, S), wexp(E["X_nonwinter"], N, S))}
with rasterio.open(f"{a.gee}/wg_static.tif") as s: st = {d: s.read(i + 1) for i, d in enumerate(s.descriptions)}
low = (st["slope"] <= 8) & (st["built_water_frac"] < 0.2); Nm = np.nanmean(N, 0)
out = {"regional": {}, "stations": {}}
for k, X in W.items():
    C = np.stack([np.nanmean(X[mon == m], 0) for m in range(1, 13)]); mj = np.nanmean(C[[4, 5]], 0)
    w, au = np.nanmean(C[[11, 0]], 0) - mj, C[7] - mj; out["regional"][k] = {}
    for lo, hi, lab in [(-1, .15, "<0.15"), (.15, .25, "0.15-0.25"), (.25, .40, "0.25-0.40"), (.40, 2, ">=0.40")]:
        m = low & (Nm >= lo) & (Nm < hi) & np.isfinite(w) & np.isfinite(au)
        out["regional"][k][lab] = dict(cells=int(m.sum()), winter=round(float(np.median(w[m])), 3), august=round(float(np.median(au[m])), 3))
ins = pd.read_csv(a.insitu, parse_dates=["date"]); ins["y"], ins["m"] = ins.date.dt.year, ins.date.dt.month
tr = prof["transform"]
for sid, (x, y, col) in {"scan2026": (589807.9, 3512416.1, "scan2026_sm5_pct"), "crn53132": (547436.9, 3495100.2, "crn53132_sm5_pct")}.items():
    c, r = int((x - tr.c) / tr.a), int((y - tr.f) / tr.e)
    sm = ins.groupby(["y", "m"])[col].agg(["mean", "count"]); sm = sm[sm["count"] >= 20]["mean"]
    df = pd.DataFrame({"y": yr, "m": mon, **{k: np.nanmean(X[:, r-1:r+2, c-1:c+2].reshape(T, -1), 1) for k, X in W.items()}})
    df["sm"] = [sm.get(t, np.nan) for t in zip(df.y, df.m)]; df = df.dropna(); row = {"months": len(df)}
    for k in W:
        an = df[k] - df.groupby("m")[k].transform("mean"); sa = df.sm - df.groupby("m").sm.transform("mean")
        row[k] = dict(r=round(pearsonr(df[k], df.sm)[0], 3), r_anom=round(pearsonr(an, sa)[0], 3))
    out["stations"][sid] = row
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
