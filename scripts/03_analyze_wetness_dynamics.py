"""Surface-wetness dynamics from the monthly OPTRAM stacks exported by 01_gee_monthly_optram.py.

Inputs (one folder, files as exported from Earth Engine; GEE may split large files into tiles,
merge them first with gdal_merge or gdalbuildvrt):
  jazan_optram_monthly_YYYY.tif, jazan_ndvi_monthly_YYYY.tif, jazan_validfrac_monthly_YYYY.tif
  jazan_chirps_mm_monthly_*.tif, jazan_smap_sm_surface_monthly_*.tif   (optional)
Optional --mask: any raster on the same 250 m grid; cells that are nodata in it are dropped
(e.g. elevation.tif from the assessment package = study-area mask).

Outputs (GeoTIFFs on the same grid + CSV + quick-look PNGs) in --out:
  optram_mean, n_valid_months, climatology_12months (12 bands), seasonal_amplitude, peak_month,
  wet_months_per_year, wetgreen_months_per_year,
  trend_sen_per_year, trend_mk_p                (deseasonalized monthly anomalies, AR(1)-corrected MK)
  summer_retention_1month, summer_retention_n_years, dry_season_baseline (post-peak persistence)
  rain_corr_best_r, rain_corr_best_lag          (OPTRAM vs CHIRPS anomalies, lag 0-2 months)
  smap_block_corr (11 km blocks), regional_monthly_series.csv, smap_block_stats.csv

Usage: python 03_analyze_wetness_dynamics.py --in gee_exports --out dynamics --mask elevation.tif
"""
import argparse
import glob
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NODATA = -9999.0


# --------------------------------------------------------------------------- IO
def band_months(src, path):
    """(year, month) per band from GEE band names 'mYYYY_MM'; else from file name + band order."""
    out = []
    for i, d in enumerate(src.descriptions):
        m = re.search(r"m?(\d{4})_(\d{2})", d or "")
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
        else:
            y = int(re.search(r"(\d{4})", Path(path).stem.split("monthly_")[-1]).group(1))
            out.append((y, i + 1))
    return out


def read_stack(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None, None, None
    arrs, months, profile = [], [], None
    for f in files:
        with rasterio.open(f) as s:
            a = s.read().astype("float32")
            a[a == NODATA] = np.nan
            if s.nodata is not None and s.nodata != NODATA:
                a[a == s.nodata] = np.nan
            arrs.append(a); months += band_months(s, f); profile = profile or s.profile
    cube = np.concatenate(arrs, 0)
    order = np.argsort([y * 12 + m for y, m in months])
    return cube[order], [months[i] for i in order], profile


def write(path, arr, profile, desc=None):
    arr = np.asarray(arr, dtype="float32")
    if arr.ndim == 2:
        arr = arr[None]
    p = profile.copy()
    p.update(count=arr.shape[0], dtype="float32", nodata=NODATA, compress="deflate", tiled=True,
             blockxsize=256, blockysize=256)
    p.pop("photometric", None)
    with rasterio.open(path, "w", **p) as d:
        d.write(np.where(np.isfinite(arr), arr, NODATA))
        if desc:
            for i, t in enumerate(desc, 1):
                d.set_band_description(i, t)


def align(cube, months, ref_months):
    """Reorder/fill a (T,H,W) cube to the reference month list (missing months = NaN)."""
    idx = {m: i for i, m in enumerate(months)}
    out = np.full((len(ref_months),) + cube.shape[1:], np.nan, "float32")
    for k, m in enumerate(ref_months):
        if m in idx:
            out[k] = cube[idx[m]]
    return out


# --------------------------------------------------------------------------- statistics
def climatology(X, mon, min_years=2):
    """X: (T, N); mon: (T,) 1..12 -> (12, N) mean by calendar month (needs >= min_years values)."""
    C = np.full((12, X.shape[1]), np.nan, "float32")
    for m in range(1, 13):
        sel = X[mon == m]
        if not sel.size:
            continue
        n = np.sum(np.isfinite(sel), 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(sel, 0)
        C[m - 1] = np.where(n >= min_years, mu, np.nan)
    return C


def sen_mk(A, t, chunk=3000, min_n=48):
    """Sen slope (units per year) and two-sided Mann-Kendall p for each column of A (T, N).

    The MK variance is inflated by (1 + r1)/(1 - r1), r1 = lag-1 autocorrelation of the
    detrended series (effective-sample-size correction for serially correlated months)."""
    T, N = A.shape
    I, J = np.triu_indices(T, 1)
    dt = (t[J] - t[I]).astype("float32")
    slope = np.full(N, np.nan, "float32"); pval = np.full(N, np.nan, "float32")
    for s in range(0, N, chunk):
        X = A[:, s:s + chunk].T                                   # (n, T)
        n = np.sum(np.isfinite(X), 1)
        ok = n >= min_n
        if not ok.any():
            continue
        X = X[ok]
        D = X[:, J] - X[:, I]                                     # (n, P)
        with np.errstate(invalid="ignore"):
            slope_ok = np.nanmedian(D / dt, 1)
        S = np.nansum(np.sign(D), 1)
        nn = n[ok].astype("float64")
        var = nn * (nn - 1) * (2 * nn + 5) / 18.0
        # serial-correlation correction: lag-1 autocorrelation of the Sen-detrended series
        tt = np.broadcast_to(t, X.shape)
        R = X - slope_ok[:, None] * (tt - t.mean())
        R = R - np.nanmean(R, 1, keepdims=True)
        r1 = np.nansum(R[:, 1:] * R[:, :-1], 1) / np.nansum(R * R, 1)
        r1 = np.clip(np.nan_to_num(r1), 0, 0.9)
        var = var * (1 + r1) / (1 - r1)
        Z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
        idx = np.arange(s, min(s + chunk, N))[ok]
        slope[idx] = slope_ok; pval[idx] = 2 * (1 - norm.cdf(np.abs(Z)))
    return slope, pval


def retention(X, years, mon, Wb, min_amp=0.10, months=(7, 8, 9)):
    """One-month retention of the summer wet-season wetness anomaly, per pixel.

    For each year: peak P = max OPTRAM in Jul-Sep; R = (W[P+1] - Wb) / (W[P] - Wb), where Wb is
    the pixel's dry-season baseline. R near 0 = wetness gone within a month; near 1 = it persists.
    Years with a weak peak (W[P] - Wb < min_amp) are skipped. Returns median R and the number of years used.
    Monthly data cannot resolve faster dry-down, so R is a monthly-scale persistence index.
    """
    T, N = X.shape
    Rs = []
    for y in np.unique(years):
        win = np.where((years == y) & np.isin(mon, months))[0]
        if len(win) < 2:
            continue
        Xw = np.where(np.isfinite(X[win]), X[win], -np.inf)
        pk = win[np.argmax(Xw, 0)]
        nxt = pk + 1
        okn = nxt < T
        wp = X[pk, np.arange(N)]
        wn = np.where(okn, X[np.clip(nxt, 0, T - 1), np.arange(N)], np.nan)
        amp = wp - Wb
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.clip((wn - Wb) / amp, -0.5, 1.5)
        R[~(amp >= min_amp) | ~np.isfinite(wn)] = np.nan
        Rs.append(R)
    if not Rs:
        return np.full(N, np.nan), np.zeros(N)
    Rs = np.vstack(Rs)
    with np.errstate(invalid="ignore"):
        return np.nanmedian(Rs, 0), np.sum(np.isfinite(Rs), 0)


def lag_corr(A, B, max_lag=2, min_pairs=36):
    """Pearson r between A (OPTRAM anomalies) and B (rain anomalies) with B leading by 0..max_lag."""
    T, N = A.shape
    R = np.full((max_lag + 1, N), np.nan, "float32")
    for L in range(max_lag + 1):
        a, b = A[L:], B[:T - L] if L else B
        m = np.isfinite(a) & np.isfinite(b)
        n = m.sum(0)
        a0 = np.where(m, a, 0); b0 = np.where(m, b, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma, mb = a0.sum(0) / n, b0.sum(0) / n
            cov = (np.where(m, (a - ma) * (b - mb), 0)).sum(0)
            va = (np.where(m, (a - ma) ** 2, 0)).sum(0); vb = (np.where(m, (b - mb) ** 2, 0)).sum(0)
            r = cov / np.sqrt(va * vb)
        R[L] = np.where(n >= min_pairs, r, np.nan)
    Rf = np.where(np.isfinite(R), R, -np.inf)
    best = np.argmax(Rf, 0)
    br = R[best, np.arange(N)]
    return br, np.where(np.isfinite(br), best, np.nan).astype("float32")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--min-valid-frac", type=float, default=0.5)
    ap.add_argument("--wet-threshold", type=float, default=0.5)
    ap.add_argument("--green-threshold", type=float, default=0.25)
    ap.add_argument("--slope", default=None, help="slope raster (degrees) on the same grid")
    ap.add_argument("--max-slope", type=float, default=None, help="keep cells with slope <= this (e.g. 8)")
    ap.add_argument("--smap-block", type=int, default=44, help="cells per side (44 x 250 m = 11 km)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = Path(a.inp)

    W, months, prof = read_stack(str(D / "jazan_optram_monthly_*.tif"))
    if W is None:
        raise SystemExit("no jazan_optram_monthly_*.tif files found")
    V, vm, _ = read_stack(str(D / "jazan_validfrac_monthly_*.tif"))
    G, gm, _ = read_stack(str(D / "jazan_ndvi_monthly_*.tif"))
    T, H, Wd = W.shape
    print(f"OPTRAM cube: {T} months ({months[0]} to {months[-1]}), grid {H} x {Wd}")
    if V is not None:
        V = align(V, vm, months); W[~(V >= a.min_valid_frac)] = np.nan
    if G is not None:
        G = align(G, gm, months); G[~np.isfinite(W)] = np.nan
    inside = np.ones((H, Wd), bool)
    if a.mask:
        with rasterio.open(a.mask) as s:
            mk = s.read(1); inside = (mk != s.nodata) & np.isfinite(mk)
    if a.slope and a.max_slope is not None:
        with rasterio.open(a.slope) as s:
            sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
        inside &= np.isfinite(sl) & (sl <= a.max_slope)
        print(f"slope <= {a.max_slope} deg: {int(inside.sum()):,} cells kept")
    pix = np.flatnonzero(inside.ravel())
    X = W.reshape(T, -1)[:, pix]
    years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months])
    t = years + (mon - 0.5) / 12.0

    def to_map(v):
        m = np.full(H * Wd, np.nan, "float32"); m[pix] = v; return m.reshape(H, Wd)

    nval = np.sum(np.isfinite(X), 0)
    write(out / "n_valid_months.tif", to_map(nval.astype("float32")), prof)
    with np.errstate(invalid="ignore"):
        write(out / "optram_mean.tif", to_map(np.where(nval >= 12, np.nanmean(X, 0), np.nan)), prof)

    C = climatology(X, mon)
    write(out / "climatology_12months.tif", np.stack([to_map(c) for c in C]), prof,
          [f"month_{m:02d}" for m in range(1, 13)])
    nC = np.sum(np.isfinite(C), 0)
    Cf = np.where(np.isfinite(C), C, -np.inf)
    amp = np.where(nC >= 9, np.nanmax(C, 0) - np.nanmin(C, 0), np.nan)
    peak = np.where(nC >= 9, np.argmax(Cf, 0) + 1, np.nan)
    write(out / "seasonal_amplitude.tif", to_map(amp), prof)
    write(out / "peak_month.tif", to_map(peak), prof)

    wet = np.where(np.isfinite(X), X >= a.wet_threshold, np.nan)
    write(out / "wet_months_per_year.tif", to_map(np.where(nval >= 24, np.nanmean(wet, 0) * 12, np.nan)), prof)
    if G is not None:
        Gx = G.reshape(T, -1)[:, pix]
        wg = np.where(np.isfinite(X) & np.isfinite(Gx), (X >= a.wet_threshold) & (Gx >= a.green_threshold), np.nan)
        write(out / "wetgreen_months_per_year.tif", to_map(np.where(nval >= 24, np.nanmean(wg, 0) * 12, np.nan)), prof)

    Aw = X - C[mon - 1]                                           # deseasonalized anomalies
    print("Sen slope / Mann-Kendall ...", flush=True)
    sl, pv = sen_mk(Aw, t)
    write(out / "trend_sen_per_year.tif", to_map(sl), prof)
    write(out / "trend_mk_p.tif", to_map(pv), prof)

    print("Summer wet-season retention ...", flush=True)
    Cd = np.where(np.isfinite(C), C, np.inf)
    driest = np.argsort(Cd, 0)[:4] + 1                            # 4 driest calendar months per pixel
    in_dry = (mon[:, None] == driest[0]) | (mon[:, None] == driest[1]) | (mon[:, None] == driest[2]) | (mon[:, None] == driest[3])
    Wb = np.nanmedian(np.where(in_dry, X, np.nan), 0)
    ret, nev = retention(X, years, mon, Wb)
    write(out / "summer_retention_1month.tif", to_map(ret), prof)
    write(out / "summer_retention_n_years.tif", to_map(nev.astype("float32")), prof)
    write(out / "dry_season_baseline.tif", to_map(Wb), prof)

    rows = {"year": years, "month": mon,
            "optram_median": np.nanmedian(X, 1),
            "optram_p25": np.nanpercentile(X, 25, 1), "optram_p75": np.nanpercentile(X, 75, 1),
            "valid_cell_fraction": np.mean(np.isfinite(X), 1)}
    if G is not None:
        rows["ndvi_mean"] = np.nanmean(Gx, 1)

    R, rm, _ = read_stack(str(D / "jazan_chirps_mm_monthly_*.tif"))
    if R is not None:
        R = align(R, rm, months); Rx = R.reshape(T, -1)[:, pix]
        rows["rain_mm_mean"] = np.nanmean(Rx, 1)
        Ar = Rx - climatology(Rx, mon)[mon - 1]
        br, bl = lag_corr(Aw, Ar)
        write(out / "rain_corr_best_r.tif", to_map(br), prof)
        write(out / "rain_corr_best_lag.tif", to_map(bl), prof)

    S, sm, _ = read_stack(str(D / "jazan_smap_sm_surface_monthly_*.tif"))
    if S is not None:
        S = align(S, sm, months); Sx = S.reshape(T, -1)[:, pix]
        rows["smap_sm_surface_mean"] = np.nanmean(Sx, 1)
        # 11 km blocks: block means of OPTRAM (>=30 % valid cells) vs SMAP, raw and anomalies
        B = a.smap_block; recs = []
        rmap = np.full((H, Wd), np.nan, "float32")
        Wf = np.where(inside[None], W, np.nan)
        for i0 in range(0, H, B):
            for j0 in range(0, Wd, B):
                blk_in = inside[i0:i0 + B, j0:j0 + B]
                if blk_in.sum() < 0.3 * B * B:
                    continue
                w = Wf[:, i0:i0 + B, j0:j0 + B].reshape(T, -1)
                s = S[:, i0:i0 + B, j0:j0 + B].reshape(T, -1)
                frac = np.mean(np.isfinite(w[:, blk_in.ravel()]), 1)
                with np.errstate(invalid="ignore"):
                    wm = np.where(frac >= 0.3, np.nanmean(w, 1), np.nan); smm = np.nanmean(s, 1)
                ok = np.isfinite(wm) & np.isfinite(smm)
                if ok.sum() < 24:
                    continue
                r_raw = np.corrcoef(wm[ok], smm[ok])[0, 1]
                cw = pd.Series(wm).groupby(mon).transform("mean").to_numpy(); cs = pd.Series(smm).groupby(mon).transform("mean").to_numpy()
                r_an = np.corrcoef((wm - cw)[ok], (smm - cs)[ok])[0, 1]
                recs.append({"row0": i0, "col0": j0, "n_months": int(ok.sum()), "r_raw": r_raw, "r_anom": r_an})
                rmap[i0:i0 + B, j0:j0 + B] = np.where(blk_in, r_an, np.nan)
        pd.DataFrame(recs).to_csv(out / "smap_block_stats.csv", index=False)
        write(out / "smap_block_corr_anom.tif", rmap, prof)
        if recs:
            print("SMAP blocks:", len(recs), "median r (anomalies):", round(float(np.median([r["r_anom"] for r in recs])), 3))

    ser = pd.DataFrame(rows); ser.to_csv(out / "regional_monthly_series.csv", index=False)

    # quick-look figures (not publication layout)
    dts = pd.to_datetime(dict(year=ser.year, month=ser.month, day=15))
    nrow = 1 + ("rain_mm_mean" in ser) + ("smap_sm_surface_mean" in ser)
    fig, axs = plt.subplots(nrow, 1, figsize=(9, 2.2 * nrow), sharex=True, squeeze=False)
    ax = axs[0, 0]; ax.fill_between(dts, ser.optram_p25, ser.optram_p75, alpha=0.3); ax.plot(dts, ser.optram_median)
    ax.set_ylabel("OPTRAM (median, IQR)")
    k = 1
    if "rain_mm_mean" in ser:
        axs[k, 0].bar(dts, ser.rain_mm_mean, width=20); axs[k, 0].set_ylabel("CHIRPS mm/month"); k += 1
    if "smap_sm_surface_mean" in ser:
        axs[k, 0].plot(dts, ser.smap_sm_surface_mean, color="C2"); axs[k, 0].set_ylabel("SMAP sm_surface")
    fig.tight_layout(); fig.savefig(out / "quicklook_regional_series.png", dpi=150); plt.close(fig)

    panels = [("optram_mean.tif", "Mean OPTRAM", "YlGnBu", (0, 0.8)), ("seasonal_amplitude.tif", "Seasonal amplitude", "magma_r", (0, 0.5)),
              ("wet_months_per_year.tif", "Wet months / year", "YlGnBu", (0, 12)), ("trend_sen_per_year.tif", "Trend (per yr)", "RdBu", (-0.03, 0.03)),
              ("summer_retention_1month.tif", "1-month retention after summer peak", "viridis", (0, 1)), ("rain_corr_best_r.tif", "r with rain anomalies", "RdBu", (-0.6, 0.6))]
    fig, axs = plt.subplots(2, 3, figsize=(11, 7))
    for axx, (f, ttl, cm, (lo, hi)) in zip(axs.ravel(), panels):
        if (out / f).exists():
            with rasterio.open(out / f) as s:
                v = s.read(1).astype("float32"); v[v == NODATA] = np.nan
            im = axx.imshow(v, cmap=cm, vmin=lo, vmax=hi); fig.colorbar(im, ax=axx, shrink=0.7)
        axx.set_title(ttl, fontsize=9); axx.set_axis_off()
    fig.tight_layout(); fig.savefig(out / "quicklook_maps.png", dpi=150); plt.close(fig)

    summ = {"months": [f"{y}-{m:02d}" for y, m in months], "cells_analyzed": int(len(pix)),
            "median_valid_months": float(np.median(nval)),
            "share_cells_significant_trend_p05": float(np.nanmean(pv < 0.05)),
            "median_trend_per_year": float(np.nanmedian(sl)), "median_summer_retention_1month": float(np.nanmedian(ret)),
            "params": vars(a),
            "caveats": ["OPTRAM is relative, uncalibrated wetness", "Mann-Kendall variance corrected for lag-1 autocorrelation (effective sample size)",
                        "monthly medians smooth single storms; retention is a monthly-scale persistence index",
                        "SMAP ~11 km vs 250 m: compare at block scale only"]}
    (out / "dynamics_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("months", "params", "caveats")}, indent=1))


if __name__ == "__main__":
    main()
