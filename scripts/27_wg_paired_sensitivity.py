"""Walnut Gulch: paired comparisons, sensitivity of the exponential edges, and SAVI-linear vs NDVI-exponential edges.

A  Paired differences on common station dates (single scenes): r(edge set) - r(reference) and winter residual
   differences, with a paired 30-day block bootstrap (1,000). Includes STR alone on the per-scene dates.
B  Sensitivity of the pooled exponential edges to percentiles (2/98, 5/95, 10/90), NDVI bin width (0.01, 0.02,
   0.04) and minimum samples per bin (75, 150, 300): validity, tilt at NDVI 0.05 and 0.40, station r and winter residual.
C  SAVI-linear vs NDVI-exponential edges fitted to the same training data (the 480 fixed points, all dates; stations
   excluded), SAVI = 1.5 (B8 - B4) / (B8 + B4 + 0.5): validity and station skill.
Usage: python 27_wg_paired_sensitivity.py --scenes <wg scene csv(.gz)> --samples <edge samples csv> --insitu <daily csv>
       --edges <script 22 json> --perscene <script 25 json not needed> --out <json>
"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import theilslopes
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--scenes", "--samples", "--insitu", "--edges", "--out")]
a = ap.parse_args(); RNG = np.random.default_rng(27); WINTER = [11, 12, 1, 2]
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
ci = lambda v: [r3(np.nanpercentile(v, 2.5)), r3(np.nanpercentile(v, 97.5))]
E = json.load(open(a.edges))["E_edges"]

def bins(x, s, lo=0.02, hi=0.80, w=0.02, minc=150, pl=5, ph=95):
    b = np.arange(lo, hi + 1e-9, w); o = []
    for l, h in zip(b[:-1], b[1:]):
        v = s[(x >= l) & (x < h)]
        if v.size >= minc: o.append(((l + h) / 2, np.percentile(v, pl), np.percentile(v, ph)))
    return np.array(o)
def fit(x, s, kind="exp", **k):
    o = bins(x, s, **k)
    if len(o) < 5: return None
    if kind == "exp":
        ds, di, *_ = theilslopes(np.log(o[:, 1]), o[:, 0]); ws, wi, *_ = theilslopes(np.log(o[:, 2]), o[:, 0])
        return dict(kind="exp", dry=[float(np.exp(di)), float(ds)], wet=[float(np.exp(wi)), float(ws)], xmax=float(o[-1, 0]))
    ds, di, *_ = theilslopes(o[:, 1], o[:, 0]); ws, wi, *_ = theilslopes(o[:, 2], o[:, 0])
    return dict(kind="lin", dry=[float(di), float(ds)], wet=[float(wi), float(ws)], xmax=float(o[-1, 0]))
def edge(e, x):
    if e["kind"] == "exp": return e["dry"][0] * np.exp(e["dry"][1] * x), e["wet"][0] * np.exp(e["wet"][1] * x)
    return e["dry"][0] + e["dry"][1] * x, e["wet"][0] + e["wet"][1] * x
def W(e, x, s):
    d, w = edge(e, x); return np.where(w > d, np.clip((s - d) / (w - d), 0, 1), np.nan)
def invalid_below(e, xmax):
    xx = np.linspace(-0.05, xmax, 400); d, w = edge(e, xx); bad = xx[w <= d]; return r3(bad.max()) if bad.size else None

sc = pd.read_csv(a.scenes)
sc = sc.groupby(["pid", "date"]).agg({**{c: "mean" for c in ["B4", "B8", "B12", "cs_cdf"]}, "stratum": "first"}).reset_index()
sc = sc[(sc.cs_cdf >= 0.6) & sc.B12.between(0.01, 1) & (sc.B8 > 0.01) & (sc.B4 > 0.005)].copy()
sc["ndvi"] = (sc.B8 - sc.B4) / (sc.B8 + sc.B4); sc["savi"] = 1.5 * (sc.B8 - sc.B4) / (sc.B8 + sc.B4 + 0.5)
sc["str"] = (1 - sc.B12) ** 2 / (2 * sc.B12); sc["date"] = pd.to_datetime(sc.date); sc["month"] = sc.date.dt.month
ins = pd.read_csv(a.insitu, parse_dates=["date"]).set_index("date")
COL = {"scan2026": "scan2026_sm5_pct", "crn53132": "crn53132_sm5_pct"}
ST = {}
for sid, col in COL.items():
    s = sc[sc.pid == sid].copy(); s["sm"] = s.date.map(ins[col]); s = s.dropna(subset=["sm"]).reset_index(drop=True)
    s["blk"] = ((s.date - s.date.min()).dt.days // 30); ST[sid] = (s, *np.nanpercentile(ins[col], [1, 99]))
pts = sc[sc.stratum != "station"]

def resid(w, sm, months):
    ok = np.isfinite(w); nw = ok & ~np.isin(months, WINTER); dj = ok & np.isin(months, [12, 1])
    if nw.sum() < 10 or dj.sum() < 3: return np.nan
    b1, b0 = np.polyfit(sm[nw], w[nw], 1); return np.mean(w[dj] - (b0 + b1 * sm[dj]))
def rr(w, sm):
    ok = np.isfinite(w) & np.isfinite(sm); return np.corrcoef(w[ok], sm[ok])[0, 1] if ok.sum() > 10 else np.nan
def skill(w, s, q1, q99):
    ok = np.isfinite(w); err = q1 + w[ok] * (q99 - q1) - s.sm.to_numpy()[ok]
    return dict(n=int(ok.sum()), r=r3(rr(w, s.sm.to_numpy())), ubrmse=r3(np.std(err)), bias=r3(err.mean()),
                winter_residual=r3(resid(w, s.sm.to_numpy(), s.month.to_numpy())))
def paired(wa, wb, s, B=1000):
    ok = np.isfinite(wa) & np.isfinite(wb); s2 = s[ok].reset_index(drop=True); wa, wb = wa[ok], wb[ok]
    sm, mo, blk = s2.sm.to_numpy(), s2.month.to_numpy(), s2.blk.to_numpy(); ub = np.unique(blk); dr, dw = [], []
    for _ in range(B):
        ii = np.concatenate([np.flatnonzero(blk == b) for b in RNG.choice(ub, ub.size)])
        dr.append(rr(wa[ii], sm[ii]) - rr(wb[ii], sm[ii])); dw.append(resid(wa[ii], sm[ii], mo[ii]) - resid(wb[ii], sm[ii], mo[ii]))
    return dict(n=int(ok.sum()), dr=r3(rr(wa, sm) - rr(wb, sm)), dr_ci=ci(dr), dwr=r3(resid(wa, sm, mo) - resid(wb, sm, mo)), dwr_ci=ci(dw))

# per-scene single-date edges (as script 25), to get the common dates
def fit_sd(d):
    return fit(d.ndvi.to_numpy(), d["str"].to_numpy(), w=0.04, minc=15, lo=0.0, hi=0.84)
SD = {}
for dt in sorted(set(ST["scan2026"][0].date) | set(ST["crn53132"][0].date)):
    e = fit_sd(pts[pts.date == dt])
    if e is not None and (o := pts[pts.date == dt]).shape[0] and invalid_below(e, max(0.2, o.ndvi.quantile(0.99))) is None: SD[dt] = e
JZ = dict(kind="lin", dry=[0.215, 1.763], wet=[0.788, 4.013])
RES = {"A_paired": {}, "B_sensitivity": {}, "C_savi_vs_ndvi": {}}
for sid, (s, q1, q99) in ST.items():
    n, t = s.ndvi.to_numpy(), s["str"].to_numpy()
    X = W(E["X"], n, t); J = W(JZ, n, t); STR = (t - t.min()) / (t.max() - t.min())
    P1 = np.array([W(SD[d], ni, ti) if d in SD else np.nan for d, ni, ti in zip(s.date, n, t)], float)
    RES["A_paired"][sid] = {
        "per_scene_dates": {"n": int(np.isfinite(P1).sum()), "r_STR_same_dates": r3(rr(np.where(np.isfinite(P1), STR, np.nan), s.sm.to_numpy())),
                            "r_X_same_dates": r3(rr(np.where(np.isfinite(P1), X, np.nan), s.sm.to_numpy()))},
        "X_minus_STR": paired(X, STR, s), "X_minus_Jazan": paired(X, J, s), "SD_minus_X": paired(P1, X, s)}
    # B sensitivity
    smp = pd.read_csv(a.samples); smp = smp[np.isfinite(smp.ndvi) & np.isfinite(smp["str"]) & (smp["str"] > 0)]
    for lab, k in {"main_p5_95_w002_m150": {}, "p2_98": dict(pl=2, ph=98), "p10_90": dict(pl=10, ph=90), "w001_m75": dict(w=0.01, minc=75),
                   "w004_m300": dict(w=0.04, minc=300), "m75": dict(minc=75), "m300": dict(minc=300)}.items():
        e = fit(smp.ndvi.to_numpy(), smp["str"].to_numpy(), hi=0.76, **k)
        ew = fit(smp.ndvi[smp.month.isin(WINTER)].to_numpy(), smp["str"][smp.month.isin(WINTER)].to_numpy(), hi=0.76, **{**k, "minc": max(30, k.get("minc", 150) // 2)})
        en = fit(smp.ndvi[~smp.month.isin(WINTER)].to_numpy(), smp["str"][~smp.month.isin(WINTER)].to_numpy(), hi=0.76, **{**k, "minc": max(30, k.get("minc", 150) // 2)})
        row = RES["B_sensitivity"].setdefault(lab, {"invalid_below": invalid_below(e, 0.75),
                  "tilt_040": r3(edge(ew, 0.40)[0] - edge(en, 0.40)[0]), "tilt_005": r3(edge(ew, 0.05)[0] - edge(en, 0.05)[0])})
        row[sid] = skill(W(e, n, t), s, q1, q99)
    # C SAVI-linear vs NDVI-exponential from the same points
    for vi in ("ndvi", "savi"):
        for kind in ("exp", "lin"):
            e = fit(pts[vi].to_numpy(), pts["str"].to_numpy(), kind=kind, lo=0.0, hi=0.80 if vi == "ndvi" else 0.60, w=0.02, minc=150)
            key = f"{vi}_{kind}"; row = RES["C_savi_vs_ndvi"].setdefault(key, {"edges": e, "invalid_below": invalid_below(e, e["xmax"])})
            row[sid] = skill(W(e, s[vi].to_numpy(), t), s, q1, q99)
json.dump(RES, open(a.out, "w"), indent=1, default=float)
print(json.dumps(RES, indent=1, default=float))

# ---- D: block-bootstrap intervals for the SAVI-linear and NDVI-exponential point-trained edges, and their paired difference
RES["D_savi_ci"] = {}
for sid, (s, q1, q99) in ST.items():
    t = s["str"].to_numpy(); C = RES["C_savi_vs_ndvi"]
    wl = W(C["savi_lin"]["edges"], s.savi.to_numpy(), t); we = W(C["ndvi_exp"]["edges"], s.ndvi.to_numpy(), t)
    blk = s.blk.to_numpy(); ub = np.unique(blk); sm, mo = s.sm.to_numpy(), s.month.to_numpy(); bl, be = [], []
    for _ in range(1000):
        ii = np.concatenate([np.flatnonzero(blk == b) for b in RNG.choice(ub, ub.size)])
        bl.append(resid(wl[ii], sm[ii], mo[ii])); be.append(resid(we[ii], sm[ii], mo[ii]))
    RES["D_savi_ci"][sid] = {"savi_lin_wr_ci": ci(bl), "ndvi_exp_wr_ci": ci(be), "savi_lin_minus_ndvi_exp": paired(wl, we, s)}
json.dump(RES, open(a.out, "w"), indent=1, default=float)
print(json.dumps(RES["D_savi_ci"], indent=1))
