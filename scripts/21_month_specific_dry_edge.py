"""Table 8, exact month-specific dry edge: W computed at 20 m in Earth Engine with a dry edge fitted for each calendar
month and the pooled wet edge (script 15, stage monthdry), aggregated to 250 m. Reported as in Table 8: winter excess
where record-mean NDVI >= 0.30 and on bare cells (< 0.10), low-slope terrain; correlation of regional anomalies with
SMAP and the paired moving-block bootstrap of its change against the pooled record; share of cells peaking in August.

Usage: python 21_month_specific_dry_edge.py --gee <base exports> --monthdry <dir with jazan_optram_monthdry_*> \
       --src <static dir with slope.tif, elevation.tif> --rev <revision dir with regional_series_variants.npz> --out <dir>
"""
import argparse, glob, importlib.util, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
import rasterio
ap = argparse.ArgumentParser()
for k in ("gee", "monthdry", "src", "rev", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(21)
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]

G = Path(a.gee)
W, months, _ = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif"))
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months)
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months)
M, mm, _ = DYN.read_stack(str(Path(a.monthdry) / "jazan_optram_monthdry_monthly_*.tif")); M = DYN.align(M, mm, months)
ok = V >= 0.5; W[~ok] = np.nan; M[~ok] = np.nan; N[~np.isfinite(W)] = np.nan
with rasterio.open(Path(a.src) / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
with rasterio.open(Path(a.src) / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
pix = np.flatnonzero(np.isfinite(el).ravel()); fl = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, XM, Gx = fl(W), fl(M), fl(N)
mon = np.array([m for _, m in months]); low = sl.ravel()[pix] <= 8
Nm = np.nanmean(DYN.climatology(Gx, mon), 0); veg, bare = low & (Nm >= 0.30), low & (Nm < 0.10)


def excess(A, m):
    C = DYN.climatology(A[:, m], mon); return r3(np.nanmedian(np.nanmean(C[[11, 0]], 0) - np.nanmean(C[[4, 5]], 0)))


def peak_aug(A):
    C = DYN.climatology(A[:, low], mon); ok_ = np.all(np.isfinite(C), 0); return r3(np.mean(np.argmax(C[:, ok_], 0) == 7))


Z = np.load(Path(a.rev) / "regional_series_variants.npz"); zm = Z["mon"]
assert len(zm) == len(mon) and np.all(zm == mon)
def zan(x): c = np.array([np.nanmean(x[zm == k]) for k in range(1, 13)]); return x - c[zm - 1]
sa = zan(Z["smap"]); x0 = zan(np.nanmedian(X[:, low], 1)); x1 = zan(np.nanmedian(XM[:, low], 1))
n = len(sa); idx = np.arange(n)
def rr(ii, x): okk = np.isfinite(x[ii]) & np.isfinite(sa[ii]); return np.corrcoef(x[ii][okk], sa[ii][okk])[0, 1]
ds = []
for _ in range(2000):
    st = RNG.integers(0, n - 11, int(np.ceil(n / 12))); ii = np.concatenate([np.arange(q, q + 12) for q in st])[:n]
    ds.append(rr(ii, x1) - rr(ii, x0))
res = dict(pooled=dict(excess_veg=excess(X, veg), excess_bare=excess(X, bare), r_smap=r3(rr(idx, x0)), peak_aug=peak_aug(X)),
           month_specific_dry_edge=dict(excess_veg=excess(XM, veg), excess_bare=excess(XM, bare), r_smap=r3(rr(idx, x1)),
                                        delta_r=r3(rr(idx, x1) - rr(idx, x0)), delta_r_ci=ci(ds), peak_aug=peak_aug(XM)),
           cells=dict(veg=int(veg.sum()), bare=int(bare.sum()), low=int(low.sum())),
           note="exact 20 m month-specific dry edge with pooled wet edge (Earth Engine stage monthdry), aggregated to 250 m")
json.dump(res, open(OUT / "month_specific_dry_edge_exact.json", "w"), indent=1); print(json.dumps(res, indent=1))
