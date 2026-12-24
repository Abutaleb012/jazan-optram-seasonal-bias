"""Per-scene edge baselines at the fixed points of both sites (an aOPTRAM-style comparison on point data).

Two scene-level edge sets are fitted from the fixed-point observations only (stations never enter the fit):
  SD  single-date edges: exponential edges through the 5th/95th STR percentiles in NDVI bins of 0.04
      (>= 15 points per bin) from the points observed on that acquisition date;
  SW  sliding-window edges: the same fit from all point observations within +/- 30 days of the date (same year),
      in the spirit of the adaptive sliding-window edges of aOPTRAM (Dong et al., 2026). This is not the published
      aOPTRAM code, which works on full images; it uses the same idea on the sampled points.
A date's edges are used only if valid (wet above dry from NDVI 0 to the 99th percentile of its NDVI).
Walnut Gulch: W at the two stations against same-day 5 cm soil moisture (r with 30-day block bootstrap, RMSE,
ubRMSE, bias after scaling W to each station's 1st-99th percentile, winter residual).
Jazan: winter excess (Dec-Jan minus May-Jun, median of points) by stratum.
Usage: python 25_per_scene_edges.py --wg <wg scene csv> --insitu <daily csv> --jz <jazan scene csv> --out <json>
"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import theilslopes
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--wg", "--insitu", "--jz", "--out")]
a = ap.parse_args(); RNG = np.random.default_rng(25); WINTER = [11, 12, 1, 2]
r3 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
ci = lambda v: [r3(np.nanpercentile(v, 2.5)), r3(np.nanpercentile(v, 97.5))]

def prep(df):
    df = df[(df.cs_cdf >= 0.60) & df.B12.between(0.01, 1) & (df.B8 > 0.01) & (df.B4 > 0.005)].copy()
    df["ndvi"] = (df.B8 - df.B4) / (df.B8 + df.B4); df["str"] = (1 - df.B12) ** 2 / (2 * df.B12)
    df["date"] = pd.to_datetime(df.date); df["month"] = df.date.dt.month; df["year"] = df.date.dt.year
    return df[df.ndvi.between(-0.1, 0.95)]

def fit_exp(d, w=0.04, minc=15):
    b = np.arange(0.0, 0.84, w); o = []
    for lo, hi in zip(b[:-1], b[1:]):
        s = d["str"][(d.ndvi >= lo) & (d.ndvi < hi)].to_numpy()
        if s.size >= minc: o.append(((lo + hi) / 2, np.percentile(s, 5), np.percentile(s, 95)))
    o = np.array(o)
    if len(o) < 4 or (o[-1, 0] - o[0, 0]) < 0.15: return None
    ds, di, *_ = theilslopes(np.log(o[:, 1]), o[:, 0]); ws, wi, *_ = theilslopes(np.log(o[:, 2]), o[:, 0])
    e = dict(dry=(np.exp(di), ds), wet=(np.exp(wi), ws)); nn = np.linspace(0, max(0.2, d.ndvi.quantile(0.99)), 60)
    return e if np.all(e["wet"][0] * np.exp(e["wet"][1] * nn) > e["dry"][0] * np.exp(e["dry"][1] * nn)) else None

def W(e, n, s):
    d = e["dry"][0] * np.exp(e["dry"][1] * n); w = e["wet"][0] * np.exp(e["wet"][1] * n); return np.clip((s - d) / (w - d), 0, 1)

def edges_by_date(pts, dates, window):
    out = {}
    for d in dates:
        tr = pts[pts.date == d] if window == 0 else pts[(pts.date - d).abs() <= pd.Timedelta(days=window)]
        e = fit_exp(tr) if window == 0 else fit_exp(tr, w=0.02, minc=30)
        if e is not None: out[d] = e
    return out

def skill(w, sm, dates, months, q1, q99):
    ok = np.isfinite(w) & np.isfinite(sm); w, sm, dates, months = w[ok], sm[ok], dates[ok], months[ok]
    err = q1 + w * (q99 - q1) - sm; blk = ((dates - dates.min()).dt.days // 30).to_numpy(); ub = np.unique(blk)
    nw = ~np.isin(months, WINTER); dj = np.isin(months, [12, 1]); rb, wb = [], []
    for _ in range(1000):
        ii = np.concatenate([np.flatnonzero(blk == b) for b in RNG.choice(ub, ub.size)])
        rb.append(np.corrcoef(w[ii], sm[ii])[0, 1]); nwi = ii[nw[ii]]; dji = ii[dj[ii]]
        c1, c0 = np.polyfit(sm[nwi], w[nwi], 1); wb.append(np.mean(w[dji] - (c0 + c1 * sm[dji])) if dji.size else np.nan)
    b1, b0 = np.polyfit(sm[nw], w[nw], 1)
    return dict(n=int(ok.sum()), r=r3(np.corrcoef(w, sm)[0, 1]), r_ci=ci(rb), rmse=r3(np.sqrt(np.mean(err ** 2))),
                ubrmse=r3(np.std(err)), bias=r3(err.mean()), winter_residual=r3(np.mean(w[dj] - (b0 + b1 * sm[dj]))), winter_residual_ci=ci(wb))

RES = {}
# ---------------- Walnut Gulch
wg = pd.read_csv(a.wg).dropna(subset=["B12"])
num = ["B4", "B8", "B12", "cs_cdf"]
wg = wg.groupby(["pid", "date"]).agg({**{c: "mean" for c in num}, "stratum": "first"}).reset_index(); wg = prep(wg)
pts = wg[wg.stratum != "station"]; ins = pd.read_csv(a.insitu, parse_dates=["date"]).set_index("date")
RES["walnut_gulch"] = {}
for lab, win in (("single_date", 0), ("window_30d", 30)):
    E = edges_by_date(pts, sorted(wg[wg.stratum == "station"].date.unique()), win); R = {"valid_dates": len(E)}
    for sid, col in {"scan2026": "scan2026_sm5_pct", "crn53132": "crn53132_sm5_pct"}.items():
        s = wg[wg.pid == sid].copy(); s["sm"] = s.date.map(ins[col]); s = s.dropna(subset=["sm"])
        q1, q99 = np.nanpercentile(ins[col], [1, 99])
        w = np.array([W(E[d], n, t) if d in E else np.nan for d, n, t in zip(s.date, s.ndvi, s["str"])])
        R[sid] = skill(w, s.sm.to_numpy(), s.date.reset_index(drop=True), s.month.to_numpy(), q1, q99)
    RES["walnut_gulch"][lab] = R
# ---------------- Jazan
jz = prep(pd.read_csv(a.jz)); jz["S"] = np.select([jz.month.isin([12, 1]), jz.month.isin([5, 6])], ["DJ", "MJ"], "x")
RES["jazan"] = {}
for lab, win in (("single_date", 0), ("window_30d", 30)):
    E = edges_by_date(jz, sorted(jz.date.unique()), win)
    jz["W"] = [W(E[d], n, t) if d in E else np.nan for d, n, t in zip(jz.date, jz.ndvi, jz["str"])]
    pm = jz[jz.S != "x"].groupby(["stratum", "pid", "S"]).W.median().unstack("S")
    RES["jazan"][lab] = {"valid_dates": len(E), "dates": int(jz.date.nunique()),
                         **{st: r3(np.nanmedian(pm.loc[st]["DJ"] - pm.loc[st]["MJ"])) for st in pm.index.get_level_values(0).unique()}}
json.dump(RES, open(a.out, "w"), indent=1); print(json.dumps(RES, indent=1))
