"""Fit ONE pooled OPTRAM trapezoid from the monthly NDVI/STR samples exported by stage `sample`.

Edges: in NDVI bins, take a low (dry) and high (wet) STR percentile, then fit a straight line
through the bin percentiles with Theil-Sen (robust to the few noisy bins at the ends).
Per-year edges and alternative percentiles are fitted too, as a sensitivity check, but only
the pooled edges are used for the export, so OPTRAM is comparable across months and years.

Usage: python 02_fit_optram_edges.py jazan_optram_edge_samples_201901_202611.csv
Writes optram_edges_pooled.json and optram_edges_qa.png next to the CSV (or --out-dir).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit_edges(df, p_lo, p_hi, ndvi_min, ndvi_max, width, min_count):
    bins = np.arange(ndvi_min, ndvi_max + 1e-9, width)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = df.str_[(df.ndvi >= lo) & (df.ndvi < hi)].to_numpy()
        if s.size >= min_count:
            rows.append(((lo + hi) / 2, np.percentile(s, p_lo), np.percentile(s, p_hi), s.size))
    b = np.array(rows)
    if len(b) < 8:
        raise RuntimeError(f"only {len(b)} NDVI bins with >= {min_count} samples; edges not identifiable")
    ds, di, _, _ = theilslopes(b[:, 1], b[:, 0])
    ws, wi, _, _ = theilslopes(b[:, 2], b[:, 0])
    x = df.ndvi.to_numpy()
    dry, wet = di + ds * x, wi + ws * x
    w = (df.str_.to_numpy() - dry) / (wet - dry)
    xs = np.linspace(ndvi_min, ndvi_max, 50)
    return {
        "dry_slope": float(ds), "dry_intercept": float(di), "wet_slope": float(ws), "wet_intercept": float(wi),
        "p_lo": p_lo, "p_hi": p_hi, "ndvi_range": [ndvi_min, ndvi_max], "bin_width": width,
        "n_bins": int(len(b)), "n_samples": int(len(df)),
        "fraction_below_dry": float(np.mean(w < 0)), "fraction_above_wet": float(np.mean(w > 1)),
        "edges_never_cross": bool(np.all((wi + ws * xs) > (di + ds * xs))),
        "bins": b.round(5).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--p-lo", type=float, default=5.0)
    ap.add_argument("--p-hi", type=float, default=95.0)
    ap.add_argument("--ndvi-min", type=float, default=0.02)
    ap.add_argument("--ndvi-max", type=float, default=0.80)
    ap.add_argument("--bin-width", type=float, default=0.02)
    ap.add_argument("--min-count", type=int, default=200)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    out = Path(a.out_dir or Path(a.csv).parent); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv).rename(columns={"str": "str_"})
    n0 = len(df)
    df = df[np.isfinite(df.ndvi) & np.isfinite(df.str_) & (df.str_ > 0) & (df.str_ < 50)]
    df = df[(df.ndvi >= a.ndvi_min) & (df.ndvi <= a.ndvi_max)]
    print(f"samples: {n0:,} read, {len(df):,} used; months: {df.groupby(['year','month']).ngroups}")

    pooled = fit_edges(df, a.p_lo, a.p_hi, a.ndvi_min, a.ndvi_max, a.bin_width, a.min_count)
    by_year = {}
    for y, g in df.groupby("year"):
        try:
            by_year[int(y)] = fit_edges(g, a.p_lo, a.p_hi, a.ndvi_min, a.ndvi_max, a.bin_width, max(30, a.min_count // 8))
        except RuntimeError as err:
            by_year[int(y)] = {"error": str(err)}
    sens = []
    for lo, hi in [(1, 99), (2, 98), (5, 95), (10, 90)]:
        e = fit_edges(df, lo, hi, a.ndvi_min, a.ndvi_max, a.bin_width, a.min_count)
        sens.append({k: e[k] for k in ["p_lo", "p_hi", "dry_slope", "dry_intercept", "wet_slope", "wet_intercept",
                                       "fraction_below_dry", "fraction_above_wet"]})
    res = {"pooled": {k: v for k, v in pooled.items()}, "by_year": by_year, "percentile_sensitivity": sens,
           "source_csv": Path(a.csv).name}
    (out / "optram_edges_pooled.json").write_text(json.dumps(res, indent=2))
    if not pooled["edges_never_cross"]:
        print("WARNING: wet and dry edges cross inside the NDVI range; inspect the QA plot")
    print(json.dumps({k: pooled[k] for k in ["dry_intercept", "dry_slope", "wet_intercept", "wet_slope",
                                             "fraction_below_dry", "fraction_above_wet"]}, indent=1))

    # QA plot
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    hb = ax.hexbin(df.ndvi, df.str_, gridsize=80, bins="log", cmap="Blues", mincnt=1,
                   extent=(a.ndvi_min, a.ndvi_max, 0, np.percentile(df.str_, 99.5)))
    xs = np.linspace(a.ndvi_min, a.ndvi_max, 20)
    b = np.array(pooled["bins"])
    ax.plot(b[:, 0], b[:, 1], "o", mfc="white", mec="#d95f02", ms=3)
    ax.plot(b[:, 0], b[:, 2], "o", mfc="white", mec="#1b9e77", ms=3)
    ax.plot(xs, pooled["dry_intercept"] + pooled["dry_slope"] * xs, color="#d95f02", lw=2, label="pooled dry edge")
    ax.plot(xs, pooled["wet_intercept"] + pooled["wet_slope"] * xs, color="#1b9e77", lw=2, label="pooled wet edge")
    ax.set_xlabel("NDVI"); ax.set_ylabel("STR"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"Pooled trapezoid, P{a.p_lo:g}/P{a.p_hi:g}, n = {len(df):,}", fontsize=9)
    fig.colorbar(hb, ax=ax, label="samples (log)")
    for y, e in by_year.items():
        if "error" in e:
            continue
        bx.plot(xs, e["dry_intercept"] + e["dry_slope"] * xs, color="#d95f02", alpha=0.5, lw=1)
        bx.plot(xs, e["wet_intercept"] + e["wet_slope"] * xs, color="#1b9e77", alpha=0.5, lw=1)
        bx.text(xs[-1], e["wet_intercept"] + e["wet_slope"] * xs[-1], str(y), fontsize=6)
    bx.plot(xs, pooled["dry_intercept"] + pooled["dry_slope"] * xs, color="k", lw=1.5, ls="--")
    bx.plot(xs, pooled["wet_intercept"] + pooled["wet_slope"] * xs, color="k", lw=1.5, ls="--")
    bx.set_xlabel("NDVI"); bx.set_title("Per-year edges (colored) vs pooled (dashed)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "optram_edges_qa.png", dpi=200); plt.close(fig)
    print("wrote", out / "optram_edges_pooled.json", "and", out / "optram_edges_qa.png")


if __name__ == "__main__":
    main()
