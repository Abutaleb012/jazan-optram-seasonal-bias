"""Fig. 9: Walnut Gulch ground stations. (a, b) Scaled monthly climatologies of 5 cm soil moisture, STR, OPTRAM W
(local pooled edges) and overpass solar zenith angle at SCAN 2026 and USCRN 53132; (c) within-month anomalies of STR
against those of soil moisture at both stations.
Usage: python make_fig9_walnut_gulch.py --gee <dir with wg_* stacks> --insitu <daily csv> --edges <wg_edges.json> --out <png>
"""
import argparse, glob, json
import numpy as np, pandas as pd, rasterio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
for k in ("gee", "insitu", "edges", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()


def rd(p):
    A, N = [], []
    for f in sorted(glob.glob(f"{a.gee}/wg_{p}_monthly_20??.tif")):
        with rasterio.open(f) as s:
            x = s.read().astype("float32"); x[x <= -9990] = np.nan; A.append(x); N += list(s.descriptions)
    return np.concatenate(A), N


N, names = rd("ndvi"); S, _ = rd("str"); V, _ = rd("validfrac")
yr = np.array([int(n[1:5]) for n in names]); mon = np.array([int(n[6:8]) for n in names])
N[V < 0.5] = np.nan; S[V < 0.5] = np.nan
E = json.load(open(a.edges))["pooled"]


def W(n, s):
    d = E["dry_i"] + E["dry_s"] * n; w = E["wet_i"] + E["wet_s"] * n
    return np.clip((s - d) / (w - d), 0, 1)


def sza(lat, m):
    doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])[np.asarray(m) - 1]
    dec = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    c = np.sin(np.radians(lat)) * np.sin(np.radians(dec)) + np.cos(np.radians(lat)) * np.cos(np.radians(dec)) * np.cos(np.radians(-18.75))
    return np.degrees(np.arccos(c))


ins = pd.read_csv(a.insitu, parse_dates=["date"]); ins["y"], ins["m"] = ins.date.dt.year, ins.date.dt.month
ST = {"SCAN 2026, Walnut Gulch #1": (589807.9, 3512416.1, "scan2026_sm5_pct", 31.74),
      "USCRN 53132, Elgin 5 S": (547436.9, 3495100.2, "crn53132_sm5_pct", 31.59)}
C = {"sm": "#0072B2", "str": "#D55E00", "W": "#009E73", "sza": "#666666"}
fig, ax = plt.subplots(1, 3, figsize=(15.5 / 2.54 * 1.6, 6.0 / 2.54 * 1.6), constrained_layout=True)
mk = ["o", "s"]
for k, (lab, (x, y, col, lat)) in enumerate(ST.items()):
    c, r = int((x - 535900) / 100), int((3535500 - y) / 100)
    n = N[:, r - 1:r + 2, c - 1:c + 2].reshape(len(mon), -1); s = S[:, r - 1:r + 2, c - 1:c + 2].reshape(len(mon), -1)
    df = pd.DataFrame({"y": yr, "m": mon, "str": np.nanmean(s, 1), "W": np.nanmean(W(n, s), 1)})
    g = ins.groupby(["y", "m"])[col].agg(["mean", "count"]); g = g[g["count"] >= 20]["mean"]
    df["sm"] = [g.get((p, q), np.nan) for p, q in zip(df.y, df.m)]; df = df.dropna()
    cl = df.groupby("m")[["sm", "str", "W"]].mean(); cl["sza"] = sza(lat, cl.index)
    sc = (cl - cl.min()) / (cl.max() - cl.min())
    A = ax[k]
    for v, nm in [("sm", "Soil moisture, 5 cm"), ("str", "STR"), ("W", "OPTRAM W, pooled edges"), ("sza", "Solar zenith angle")]:
        A.plot(sc.index, sc[v], color=C[v], lw=1.8 if v != "sza" else 1.2, ls="-" if v != "sza" else "--", marker="o" if v != "sza" else None, ms=3, label=nm)
    A.set_xticks(range(1, 13)); A.set_xticklabels(list("JFMAMJJASOND")); A.set_ylim(-0.05, 1.05)
    A.set_title(f"({'ab'[k]}) {lab}", loc="left", fontsize=9); A.set_ylabel("Scaled climatology (0 = min, 1 = max)" if k == 0 else "")
    A.grid(alpha=0.25, lw=0.5)
    an = df.groupby("m")[["sm", "str"]].transform(lambda v: v - v.mean())
    rr = np.corrcoef(an["sm"], an["str"])[0, 1]
    ax[2].scatter(an["sm"], an["str"], s=12, marker=mk[k], facecolor="none", edgecolor=["#0072B2", "#CC79A7"][k], lw=0.8,
                  label=f"{lab.split(',')[0]} (r = {rr:.2f}, n = {len(an)})")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
ax[2].set_xlabel("Soil moisture anomaly (percentage points)"); ax[2].set_ylabel("STR anomaly")
ax[2].set_title("(c) Within-month anomalies", loc="left", fontsize=9); ax[2].legend(fontsize=7, frameon=False, loc="upper left")
ax[2].axhline(0, color="#999", lw=0.5); ax[2].axvline(0, color="#999", lw=0.5); ax[2].grid(alpha=0.25, lw=0.5)
for A in ax: A.tick_params(labelsize=8)
fig.savefig(a.out, dpi=300); fig.savefig(a.out.replace(".png", ".pdf"))
print("saved", a.out)
