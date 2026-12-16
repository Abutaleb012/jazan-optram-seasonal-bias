"""Further checks asked for in the second review round.

X1  Seasonal tilt winter by winter: dry edge at NDVI 0.40 (and 0.05) fitted to each Nov-Feb against the
    following Mar-Oct, from the 20 m edge samples.
X2  Standardised seasonal changes: Dec-Jan and August minus May-Jun, in units of each product's
    standard deviation of monthly anomalies (OPTRAM by class, SMAP, ERA5-Land, CHIRPS).
X3  Rain response: regional monthly anomalies of W, SMAP and ERA5-Land regressed on the CHIRPS anomaly,
    separately in Jul-Sep and Nov-Feb; and the winter excess against Dec-Jan rainfall, winter by winter.
X4  Trend of the regional anomaly series for vegetated and bare low-slope cells, all months and without Dec-Feb.
X5  Winter change in W split into STR and NDVI parts WITHOUT clipping W (the clipped version saturates in the
    densest classes).
X6  Paired moving-block bootstrap of the change in SMAP correlation when Dec-Feb is removed.

Usage: python 16_extra_checks.py --gee <base exports> --new <exports 2> --src <assessment dir> --samples <csv> --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from scipy.stats import theilslopes, kendalltau, pearsonr

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dyn", HERE / "03_analyze_wetness_dynamics.py")
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
warnings.filterwarnings("ignore", category=RuntimeWarning)
ap = argparse.ArgumentParser()
for k in ("gee", "new", "src", "samples", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
G, NW, S_DIR, OUT = Path(a.gee), Path(a.new), Path(a.src), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RES = {}
def r3(v): return None if v is None or not np.isfinite(v) else round(float(v), 3)


def fit(d, minc=60):
    bins = np.arange(0.02, 0.80 + 1e-9, 0.02); b = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= minc: b.append(((lo + hi) / 2, np.percentile(s, 5)))
    b = np.array(b)
    if len(b) < 6: return None
    s, i, *_ = theilslopes(b[:, 1], b[:, 0]); return i, s, float(b[-1, 0])


# X1
smp = pd.read_csv(a.samples); smp = smp[(smp.ndvi >= 0.02) & (smp.ndvi <= 0.80)]
X1 = {}
for y in range(2020, 2027):
    w = smp[((smp.year == y - 1) & (smp.month.isin([11, 12]))) | ((smp.year == y) & smp.month.isin([1, 2]))]
    n = smp[(smp.year == y) & smp.month.between(3, 10)]
    ew, en = fit(w), fit(n)
    if ew is None or en is None: continue
    X1[f"Nov {y-1} - Feb {y}"] = dict(n_winter=int(len(w)), n_other=int(len(n)),
        winter_minus_other_at040=r3((ew[0] + 0.40 * ew[1]) - (en[0] + 0.40 * en[1])),
        winter_minus_other_at005=r3((ew[0] + 0.05 * ew[1]) - (en[0] + 0.05 * en[1])), winter_max_ndvi_bin=r3(ew[2]))
RES["X1_tilt_by_winter"] = X1
print("X1", json.dumps(X1))

# inputs
W, months, prof = DYN.read_stack(str(G / "jazan_optram_monthly_*.tif"))
V, vm, _ = DYN.read_stack(str(G / "jazan_validfrac_monthly_*.tif")); V = DYN.align(V, vm, months); W[~(V >= 0.5)] = np.nan
N, nm, _ = DYN.read_stack(str(G / "jazan_ndvi_monthly_*.tif")); N = DYN.align(N, nm, months); N[~np.isfinite(W)] = np.nan
R, rm, _ = DYN.read_stack(str(G / "jazan_chirps_mm_monthly_*.tif")); R = DYN.align(R, rm, months)
S, sm, _ = DYN.read_stack(str(G / "jazan_smap_sm_surface_monthly_*.tif")); S = DYN.align(S, sm, months)
E, em, _ = DYN.read_stack(str(NW / "jazan_era5_swvl1_monthly_*.tif")); E = DYN.align(E, em, months)
with rasterio.open(S_DIR / "elevation.tif") as s: el = s.read(1).astype("float32"); el[el == s.nodata] = np.nan
with rasterio.open(S_DIR / "slope.tif") as s: sl = s.read(1).astype("float32"); sl[sl == s.nodata] = np.nan
pix = np.flatnonzero(np.isfinite(el).ravel()); fl = lambda A: A.reshape(A.shape[0], -1)[:, pix]
X, Gx, Rx, Sx, Ex = fl(W), fl(N), fl(R), fl(S), fl(E)
low = sl.ravel()[pix] <= 8
years = np.array([y for y, _ in months]); mon = np.array([m for _, m in months]); t = years + (mon - 0.5) / 12
Nm = np.nanmean(DYN.climatology(Gx, mon), 0)
series = {"optram_vegetated": np.nanmedian(X[:, low & (Nm >= 0.30)], 1), "optram_bare": np.nanmedian(X[:, low & (Nm < 0.10)], 1),
          "optram_all_low_slope": np.nanmedian(X[:, low], 1), "smap": np.nanmean(Sx[:, low], 1),
          "era5": np.nanmean(Ex[:, low], 1), "chirps_mm": np.nanmean(Rx[:, low], 1)}
def anom(x): c = np.array([np.nanmean(x[mon == m]) for m in range(1, 13)]); return x - c[mon - 1], c

# X2
X2 = {}
for k, x in series.items():
    an, c = anom(x); sd = np.nanstd(an)
    mj = c[[4, 5]].mean()
    X2[k] = dict(dj_minus_mj_z=r3((c[[11, 0]].mean() - mj) / sd), aug_minus_mj_z=r3((c[7] - mj) / sd), anomaly_sd=r3(sd),
                 dj_minus_mj=r3(c[[11, 0]].mean() - mj), aug_minus_mj=r3(c[7] - mj))
RES["X2_standardised_changes"] = X2
print("X2", json.dumps(X2))

# X3
X3 = {}
ra, _ = anom(series["chirps_mm"])
for k in ("optram_vegetated", "optram_bare", "optram_all_low_slope", "smap", "era5"):
    xa, _ = anom(series[k]); row = {}
    for lab, ms in [("Jul-Sep", (7, 8, 9)), ("Nov-Feb", (11, 12, 1, 2))]:
        ok = np.isin(mon, ms) & np.isfinite(xa) & np.isfinite(ra)
        sl_ = np.polyfit(ra[ok], xa[ok], 1)[0]
        row[lab] = dict(n=int(ok.sum()), r=r3(pearsonr(ra[ok], xa[ok])[0]), slope_per_10mm=r3(10 * sl_))
    X3[k] = row
# winter excess vs Dec-Jan rainfall, winter by winter
rows = []
for y in range(2020, 2027):
    dj = [i for i in range(len(months)) if (years[i] == y and mon[i] == 1) or (years[i] == y - 1 and mon[i] == 12)]
    mj = [i for i in range(len(months)) if years[i] == y and mon[i] in (5, 6)]
    if len(dj) < 2 or len(mj) < 2: continue
    rows.append(dict(winter=f"{y-1}/{y}", rain_dj_mm=r3(series["chirps_mm"][dj].sum()),
                     excess_veg=r3(series["optram_vegetated"][dj].mean() - series["optram_vegetated"][mj].mean()),
                     smap_dj_minus_mj=r3(series["smap"][dj].mean() - series["smap"][mj].mean())))
df = pd.DataFrame(rows)
X3["by_winter"] = rows
X3["r_excess_vs_dj_rain"] = r3(pearsonr(df.rain_dj_mm, df.excess_veg)[0])
RES["X3_rain_response"] = X3
print("X3", json.dumps(X3))

# X4
X4 = {}
for k in ("optram_vegetated", "optram_bare", "optram_all_low_slope", "smap"):
    xa, _ = anom(series[k])
    for lab, keep in [("all months", np.ones_like(mon, bool)), ("without Dec-Feb", ~np.isin(mon, [12, 1, 2]))]:
        ok = keep & np.isfinite(xa)
        s, *_ = theilslopes(xa[ok], t[ok]); tau, p = kendalltau(t[ok], xa[ok])
        X4[f"{k}, {lab}"] = dict(sen_slope_per_year=r3(s), kendall_p=r3(p), n=int(ok.sum()))
RES["X4_trends"] = X4
print("X4", json.dumps(X4))

# X5 unclipped STR / NDVI split
import json as _j
P = _j.load(open(HERE.parent / "params" / "optram_edges_pooled.json"))["pooled"]
di, ds, wi, ws = P["dry_intercept"], P["dry_slope"], P["wet_intercept"], P["wet_slope"]
ST, stm, _ = DYN.read_stack(str(NW / "jazan_str_monthly_*.tif")); ST = DYN.align(ST, stm, months); ST[~(V >= 0.5)] = np.nan
CS = DYN.climatology(fl(ST), mon); CN = DYN.climatology(Gx, mon)
def wfun(s_, n_): return (s_ - di - ds * n_) / ((wi - di) + (ws - ds) * n_)
s_dj, s_mj = np.nanmean(CS[[11, 0]], 0), np.nanmean(CS[[4, 5]], 0); n_dj, n_mj = np.nanmean(CN[[11, 0]], 0), np.nanmean(CN[[4, 5]], 0)
tot = wfun(s_dj, n_dj) - wfun(s_mj, n_mj)
sp = 0.5 * ((wfun(s_dj, n_mj) - wfun(s_mj, n_mj)) + (wfun(s_dj, n_dj) - wfun(s_mj, n_dj))); npart = tot - sp
X5 = {}
for lo, hi, lab in [(-1, 0.10, "< 0.10"), (0.10, 0.15, "0.10-0.15"), (0.15, 0.30, "0.15-0.30"), (0.30, 0.50, "0.30-0.50"), (0.50, 2, "> 0.50")]:
    m = low & (Nm >= lo) & (Nm < hi) & np.isfinite(tot)
    X5[lab] = dict(n=int(m.sum()), w_change=r3(np.median(tot[m])), from_str=r3(np.median(sp[m])), from_ndvi=r3(np.median(npart[m])))
RES["X5_split_unclipped"] = X5
print("X5", json.dumps(X5))

# X6
Z = np.load(Path(a.out).parent / "regional_series_variants.npz"); zm = Z["mon"]
def zan(x): c = np.array([np.nanmean(x[zm == k]) for k in range(1, 13)]); return x - c[zm - 1]
o, s_ = zan(Z["original"]), zan(Z["smap"]); okk = np.isfinite(o) & np.isfinite(s_); keep = ~np.isin(zm, [12, 1, 2])
rng = np.random.default_rng(16); n = len(o)
def rr(ii, sub): ii = ii[sub[ii] & okk[ii]]; return np.corrcoef(o[ii], s_[ii])[0, 1]
allm = np.ones(n, bool); d0 = rr(np.arange(n), keep) - rr(np.arange(n), allm); ds_ = []
for _ in range(2000):
    st = rng.integers(0, n - 11, int(np.ceil(n / 12))); ii = np.concatenate([np.arange(q, q + 12) for q in st])[:n]
    ds_.append(rr(ii, keep) - rr(ii, allm))
RES["X6_decfeb_removed_r_change"] = dict(diff=r3(d0), ci95=[r3(np.percentile(ds_, 2.5)), r3(np.percentile(ds_, 97.5))])
print("X6", RES["X6_decfeb_removed_r_change"])
json.dump(RES, open(OUT / "extra_checks.json", "w"), indent=1)
