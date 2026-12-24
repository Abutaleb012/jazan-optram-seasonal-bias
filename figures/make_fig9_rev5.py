"""Fig. 9 (revision 5): Walnut Gulch trapezoids and station climatologies.
(a) Edge samples with the local linear edges (invalid where the wet edge falls below the dry edge) and the
exponential edges used in the paper; Jazan pooled edges for reference. (b) Winter and non-winter exponential
edges with the 5th/95th STR percentiles per NDVI bin. (c, d) Scaled monthly climatologies at the two stations:
5 cm soil moisture, STR, W with the exponential edges, and the overpass solar zenith angle.
Usage: python make_fig9_rev5.py --gee <wg exports> --insitu <daily csv> --edges <script 22 json> --out <png>"""
import argparse, glob
import json
import numpy as np, pandas as pd, rasterio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k, required=True) for k in ("gee", "insitu", "edges", "out")]
a = ap.parse_args()
E = json.load(open(a.edges))["E_edges"]
smp = pd.read_csv(glob.glob(f"{a.gee}/wg_optram_edge_samples_*.csv")[0])
smp = smp[np.isfinite(smp.ndvi) & np.isfinite(smp["str"]) & (smp["str"] > 0) & smp.ndvi.between(0, 0.8)]
def ed(e, n):
    if e["kind"] == "exp": return e["dry"][0] * np.exp(e["dry"][1] * n), e["wet"][0] * np.exp(e["wet"][1] * n)
    return e["dry"][0] + e["dry"][1] * n, e["wet"][0] + e["wet"][1] * n
def pct(d):
    b = np.arange(0.02, 0.76, 0.02); o = []
    for lo, hi in zip(b[:-1], b[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= 150: o.append(((lo + hi) / 2, np.percentile(s, 5), np.percentile(s, 95)))
    return np.array(o)
CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "grey": "#666666", "pink": "#CC79A7"}
fig, ax = plt.subplots(2, 2, figsize=(17 / 2.54, 13.5 / 2.54), constrained_layout=True)
n = np.linspace(0.0, 0.75, 200)
A = ax[0, 0]
A.hexbin(smp.ndvi, smp["str"], gridsize=70, bins="log", cmap="Greys", mincnt=1, extent=(0, 0.8, 0, 5), linewidths=0)
d, w = ed(E["L0"], n); A.plot(n, d, color=CB["verm"], lw=1.3, ls="--", label="Linear, local (dry, wet)"); A.plot(n, w, color=CB["verm"], lw=1.3, ls="--")
A.axvspan(0, E["L0"]["validity"]["invalid_below"], color=CB["verm"], alpha=0.12, lw=0)
A.text(0.005, 4.6, "wet < dry", color=CB["verm"], fontsize=7)
d, w = ed(E["X"], n); A.plot(n, d, color=CB["blue"], lw=1.8, label="Exponential, local (dry, wet)"); A.plot(n, w, color=CB["blue"], lw=1.8)
d, w = ed(E["J"], n); A.plot(n, d, color=CB["grey"], lw=1, ls=":", label="Jazan pooled (dry, wet)"); A.plot(n, w, color=CB["grey"], lw=1, ls=":")
A.set_xlim(0, 0.75); A.set_ylim(0, 5); A.set_xlabel("NDVI"); A.set_ylabel("STR"); A.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
A.set_title("(a) Pooled edges, 140,452 samples", loc="left", fontsize=9)
A = ax[0, 1]
for lab, msk, c in [("Winter (Nov to Feb)", smp.month.isin([11, 12, 1, 2]), CB["blue"]), ("Mar to Oct", ~smp.month.isin([11, 12, 1, 2]), CB["orange"])]:
    p = pct(smp[msk]); A.scatter(p[:, 0], p[:, 1], s=9, color=c); A.scatter(p[:, 0], p[:, 2], s=9, facecolor="none", edgecolor=c)
    e = E["X_winter" if "Winter" in lab else "X_nonwinter"]; d, w = ed(e, n[n <= e["nmax"]]); nn = n[n <= e["nmax"]]
    A.plot(nn, d, color=c, lw=1.6, label=lab + ", dry"); A.plot(nn, w, color=c, lw=1.6, ls="--", label=lab + ", wet")
A.set_xlim(0, 0.75); A.set_ylim(0, 5); A.set_xlabel("NDVI"); A.set_ylabel("STR"); A.legend(fontsize=6.5, frameon=False, loc="upper left")
A.set_title("(b) Seasonal exponential edges", loc="left", fontsize=9)
ins = pd.read_csv(a.insitu, parse_dates=["date"]); ins["y"], ins["m"] = ins.date.dt.year, ins.date.dt.month
def rd(p):
    X, nm = [], []
    for f in sorted(glob.glob(f"{a.gee}/wg_{p}_monthly_20??.tif")):
        with rasterio.open(f) as s: x = s.read().astype("float32"); x[x <= -9990] = np.nan; X.append(x); nm += list(s.descriptions)
    return np.concatenate(X), nm
N, names = rd("ndvi"); S, _ = rd("str"); V, _ = rd("validfrac"); N[V < 0.5] = np.nan; S[V < 0.5] = np.nan
yr = np.array([int(x[1:5]) for x in names]); mon = np.array([int(x[6:8]) for x in names])
def sza(lat, m):
    doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])[np.asarray(m) - 1]
    dec = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    c = np.sin(np.radians(lat)) * np.sin(np.radians(dec)) + np.cos(np.radians(lat)) * np.cos(np.radians(dec)) * np.cos(np.radians(-18.75))
    return np.degrees(np.arccos(c))
ST = [("(c) SCAN 2026, Walnut Gulch #1", 589807.9, 3512416.1, "scan2026_sm5_pct", 31.74),
      ("(d) USCRN 53132, Elgin 5 S", 547436.9, 3495100.2, "crn53132_sm5_pct", 31.59)]
for k, (lab, x, y, col, lat) in enumerate(ST):
    c, r = int((x - 535900) / 100), int((3535500 - y) / 100)
    nn = N[:, r - 1:r + 2, c - 1:c + 2].reshape(len(mon), -1); ss = S[:, r - 1:r + 2, c - 1:c + 2].reshape(len(mon), -1)
    d, w = ed(E["X"], nn); Wx = np.clip((ss - d) / (w - d), 0, 1)
    df = pd.DataFrame({"y": yr, "m": mon, "str": np.nanmean(ss, 1), "W": np.nanmean(Wx, 1)})
    g = ins.groupby(["y", "m"])[col].agg(["mean", "count"]); g = g[g["count"] >= 20]["mean"]
    df["sm"] = [g.get(t, np.nan) for t in zip(df.y, df.m)]; df = df.dropna()
    cl = df.groupby("m")[["sm", "str", "W"]].mean(); cl["sza"] = sza(lat, cl.index); sc = (cl - cl.min()) / (cl.max() - cl.min())
    A = ax[1, k]
    for v, nm, cc in [("sm", "Soil moisture, 5 cm", CB["blue"]), ("str", "STR", CB["verm"]), ("W", "W, exponential edges", CB["green"]), ("sza", "Solar zenith angle", CB["grey"])]:
        A.plot(sc.index, sc[v], color=cc, lw=1.2 if v == "sza" else 1.7, ls="--" if v == "sza" else "-", marker=None if v == "sza" else "o", ms=3, label=nm)
    A.axvspan(0.5, 2.5, color="#56B4E9", alpha=0.12, lw=0); A.axvspan(11.5, 12.5, color="#56B4E9", alpha=0.12, lw=0)
    A.set_xticks(range(1, 13)); A.set_xticklabels(list("JFMAMJJASOND")); A.set_ylim(-0.05, 1.05); A.set_xlim(0.5, 12.5)
    A.set_title(lab, loc="left", fontsize=9); A.set_ylabel("Scaled monthly mean (0 = min, 1 = max)" if k == 0 else "")
for A in ax.flat: A.tick_params(labelsize=7.5); A.xaxis.label.set_size(8); A.yaxis.label.set_size(8)
h, l = ax[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=7, frameon=False)
fig.savefig(a.out, dpi=300)
print("ok")
