"""Test a dry-edge-anchored correction: month-specific dry edge, pooled range (wet - dry).
Rationale: in a dryland, the driest pixels at each NDVI are dry soil in every month, so the dry edge
should not move with rain; a seasonal shift of the dry edge measures non-moisture effects.
Approximate 250 m test (STR recovered from W). Usage: python 09_dry_edge_anchor.py <gee> <src> <revision_dir>"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, rasterio
HERE = Path(__file__).resolve().parent
def load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
DYN = load("dyn", "03_analyze_wetness_dynamics.py")
G, S_DIR, REV = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.load(open(REV / "revision_results.json")); E = R["edges"]; P = E["pooled"]; BM = E["by_month"]
W, months, prof = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif")); T = W.shape[0]
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); W[~(DYN.align(V, vm, months) >= 0.5)] = np.nan
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months)
S, sm, _ = DYN.read_stack(str(G / "jazan_smap_sm_surface_monthly_*.tif")); S = DYN.align(S, sm, months)
with rasterio.open(S_DIR / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
with rasterio.open(S_DIR / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
low = (np.isfinite(el) & (sl <= 8)).ravel(); pix = np.flatnonzero(low)
X = W.reshape(T, -1)[:, pix]; Gx = N.reshape(T, -1)[:, pix]; Sx = S.reshape(T, -1)[:, pix]
mon = np.array([m for _, m in months]); years = np.array([y for y, _ in months])
d0 = P["dry_i"] + P["dry_s"] * Gx; w0 = P["wet_i"] + P["wet_s"] * Gx
inter = np.isfinite(X) & (X > 0) & (X < 1)
STR = np.where(inter, d0 + X * (w0 - d0), np.nan)
Wa = np.full_like(X, np.nan)
for k in range(T):
    b = BM[str(mon[k])]; dm = b["dry_i"] + b["dry_s"] * Gx[k]
    Wa[k] = np.clip((STR[k] - dm) / (w0[k] - d0[k]), 0, 1)
Wp = np.clip((STR - d0) / (w0 - d0), 0, 1)
CN = DYN.climatology(Gx, mon); Nm = np.nanmean(CN, 0)
def report(Xv, lab):
    C = DYN.climatology(Xv, mon); nC = np.sum(np.isfinite(C), 0)
    pk = np.where(nC >= 9, np.argmax(np.where(np.isfinite(C), C, -np.inf), 0) + 1, np.nan); pk = pk[np.isfinite(pk)]
    ex = np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[4, 5]], 0)
    nval = np.sum(np.isfinite(Xv), 0); wet = np.where(np.isfinite(Xv), Xv >= 0.5, np.nan); wm = np.nanmean(wet, 0) * 12
    wg = np.where(np.isfinite(Xv) & np.isfinite(Gx), (Xv >= 0.5) & (Gx >= 0.25), np.nan); wgm = np.nanmean(wg, 0) * 12
    Cd = np.where(np.isfinite(C), C, np.inf); dr = np.argsort(Cd, 0)[:4] + 1
    ind = np.zeros_like(Xv, bool)
    for j in range(4): ind |= mon[:, None] == dr[j]
    Wb = np.nanmedian(np.where(ind, Xv, np.nan), 0); ret, _ = DYN.retention(Xv, years, mon, Wb)
    reg = np.nanmedian(Xv, 1); sreg = np.nanmean(Sx, 1)
    an = lambda x: x - np.array([np.nanmean(x[mon == m]) for m in range(1, 13)])[mon - 1]
    oa, sa = an(reg), an(sreg); ok = np.isfinite(oa) & np.isfinite(sa); okn = ok & ~((years == 2024) & (mon == 8))
    return dict(label=lab, peak_aug=round(float(np.mean(pk == 8)), 3), peak_decjan=round(float(np.mean(np.isin(pk, [12, 1]))), 3),
                peak_julsep=round(float(np.mean(np.isin(pk, [7, 8, 9]))), 3),
                wet6_share=round(float(np.mean(wm[nval >= 24] >= 6)), 3), wetgreen3_share=round(float(np.mean(wgm[nval >= 24] >= 3)), 3),
                retention_median=round(float(np.nanmedian(ret)), 3),
                excess_veg=round(float(np.nanmedian(ex[Nm >= 0.30])), 3), excess_bare=round(float(np.nanmedian(ex[Nm < 0.10])), 3),
                excess_sparse=round(float(np.nanmedian(ex[(Nm >= 0.15) & (Nm < 0.30)])), 3),
                smap_r=round(float(np.corrcoef(oa[ok], sa[ok])[0, 1]), 3), smap_r_no_aug2024=round(float(np.corrcoef(oa[okn], sa[okn])[0, 1]), 3),
                climatology=[round(float(np.nanmedian(C[m])), 3) for m in range(12)])
out = [report(Wp, "pooled (approx. pipeline)"), report(Wa, "dry-edge anchored (month-specific dry edge)")]
json.dump(out, open(REV / "dry_edge_anchor_results.json", "w"), indent=1)
reg = {"pooled": np.nanmedian(Wp, 1), "anchored": np.nanmedian(Wa, 1)}
np.savez_compressed(REV / "regional_series_anchor.npz", **reg)
for o in out: print(o)
