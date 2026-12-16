"""Revision 3 figures: Fig. 3 (tilt with year-bootstrap intervals), Fig. 5 (is the excess water?) and
Fig. 7 (optical sources at the fixed points). Reads the outputs of scripts 10, 13, 14 and 16.

Usage: python make_rev2_figures.py <revision_dir> <scene_points.csv> <edge_samples.csv> <regional_monthly_series.csv> <out_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REV, SCENES, SAMPLES, SERIES, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
MON = list("JFMAMJJASOND"); m12 = np.arange(1, 13)
U1 = json.load(open(REV / "unc" / "u1_cache.json")); UNC = json.load(open(REV / "unc" / "uncertainty_edges.json"))
MT = json.load(open(REV / "mech2" / "mechanism_tests.json")); X = json.load(open(REV / "extra" / "extra_checks.json"))
MR = json.load(open(REV / "mech" / "mechanism_results.json")); P1 = json.load(open(REV / "r3" / "round3_checks.json"))["P1_season_specific_edges_at_points"]; EDG = json.load(open(REV / "revision_results.json"))["edges"]
GREY, VEG, BARE, BLUE, RAIN = "#4d4d4d", "#1b7837", "#b2875a", "#2166ac", "#9ecae1"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 3
df = pd.read_csv(SAMPLES); df = df[(df.ndvi >= 0.02) & (df.ndvi <= 0.8) & (df["str"] > 0) & (df["str"] < 50)]
rain = pd.read_csv(SERIES).groupby("month").rain_mm_mean.mean().values
ev = lambda e, n: (e["dry_i"] + e["dry_s"] * n, e["wet_i"] + e["wet_s"] * n)
fig = plt.figure(figsize=(7.1, 6.2))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.75, 0.32], hspace=0.45, wspace=0.28)
a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :]); d = fig.add_subplot(gs[2, :], sharex=c)
xx = np.linspace(0.02, 0.8, 30)
hb = a.hexbin(df.ndvi, df["str"], gridsize=70, extent=(0, 0.8, 0, 4.5), bins="log", cmap="Greys", mincnt=1, lw=0)
dd, ww = ev(EDG["pooled"], xx); a.plot(xx, dd, "k", lw=1.2); a.plot(xx, ww, "k", lw=1.2, label="Pooled edges")
a.set(xlim=(0, 0.8), ylim=(0, 4.5), xlabel="NDVI", ylabel="STR"); a.set_title(f"a  Pooled trapezoid, {len(df):,} samples")
a.legend(loc="upper left", frameon=False, fontsize=6.5)
cb = fig.colorbar(hb, ax=a, pad=0.02, aspect=25); cb.set_label("Samples (log)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
w_ = df.month.isin([11, 12, 1, 2])
for sel, col in [(~w_, "#e6a76b"), (w_, "#5b8fc7")]:
    s_ = df[sel].sample(6000, random_state=1); b.scatter(s_.ndvi, s_["str"], s=1, c=col, alpha=0.25, lw=0, rasterized=True)
for key, col, lab in [("nonwinter", "#b35806", "Mar to Oct"), ("winter_NovFeb", "#1f4e8c", "Nov to Feb")]:
    dd, ww = ev(EDG[key], xx); b.plot(xx, dd, color=col, lw=1.4); b.plot(xx, ww, color=col, lw=1.4, label=lab)
b.set(xlim=(0, 0.8), ylim=(0, 4.5), xlabel="NDVI", ylabel="STR"); b.set_title("b  Edges fitted by season")
b.legend(loc="upper left", frameon=False, fontsize=6.5, title="Edge fit", title_fontsize=6.5)
bm = U1["by_month"]
for key, lab, mk in [("dry_at040", "NDVI 0.40", "o"), ("dry_at005", "NDVI 0.05", "s")]:
    est = np.array([bm[str(k)][key] for k in m12]); ci = np.array([bm[str(k)][key + "_ci"] for k in m12])
    c.fill_between(m12, ci[:, 0], ci[:, 1], color="#8c510a", alpha=0.15 if mk == "o" else 0.08, lw=0)
    c.plot(m12, est, "-" if mk == "o" else "--", marker=mk, ms=3, color="#8c510a", lw=1.2, label=f"Dry edge at {lab}")
for x0, x1 in [(0.5, 2.5), (10.5, 12.5)]: c.axvspan(x0, x1, color="#dbe7f3", alpha=0.5, lw=0, zorder=-1)
c.set_ylabel("STR of the dry edge"); c.set_title("c  Dry edge fitted month by month, with 95% year-bootstrap intervals")
c.legend(loc="center right", frameon=False, fontsize=6.5); plt.setp(c.get_xticklabels(), visible=False)
d.bar(m12, rain, color=RAIN, width=0.6); d.set_ylabel("Rain (mm)", fontsize=6.5); d.set_xticks(m12); d.set_xticklabels(MON)
d.set_xlim(0.5, 12.5); d.set_title("d  Mean monthly rainfall (CHIRPS, low-slope terrain)")
save(fig, "R_Fig03_seasonal_trapezoid")

# ---------------------------------------------------------------- Fig. 5
U3 = UNC["U3_winter_august_ratios"]; labs = list(U3["optram"].keys()); xi = np.arange(len(labs))
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw=dict(wspace=0.85, width_ratios=[1.25, 1, 1.1]))
a = ax[0]; w = 0.36
for j, (k, col, nm) in enumerate([("optram", "#d95f02", "OPTRAM W"), ("s1_vv", BLUE, "Sentinel-1 VV")]):
    est = np.array([U3[k][l]["estimate"] for l in labs]); ci = np.array([U3[k][l]["ci95"] for l in labs])
    top = np.minimum(ci[:, 1], 4.0)
    a.bar(xi + (j - 0.5) * w, est, w, color=col, label=nm)
    a.errorbar(xi + (j - 0.5) * w, est, yerr=[est - ci[:, 0], top - est], fmt="none", ecolor="#333", lw=0.7, capsize=1.5)
    for i in np.flatnonzero(ci[:, 1] > 4.0): a.text(xi[i] + (j - 0.5) * w, 4.02, f"{ci[i, 1]:.0f}", ha="center", va="bottom", fontsize=5.5)
for k, col, ls in [("smap", "#33a02c", "--"), ("era5", "#6a3d9a", ":")]:
    a.axhline(U3[k]["estimate"], color=col, ls=ls, lw=1.1, label=f"{k.upper().replace('ERA5', 'ERA5-Land').replace('SMAP', 'SMAP L4')} ({U3[k]['estimate']:.2f})")
a.axhline(1, color="#999", lw=0.6); a.axhline(0.5, color="#999", lw=0.6, ls="-."); a.axhline(0, color="#444", lw=0.6)
a.set_xticks(xi); a.set_xticklabels([l.replace("-", "–\n") if "-" in l else l.replace(" ", "\n") for l in labs], fontsize=6)
a.set_ylim(-0.3, 4.3); a.set_xlabel("Record-mean NDVI class"); a.set_ylabel("Winter change / August change")
a.set_title("a  Winter relative to August"); a.legend(frameon=False, fontsize=5.6, loc="center left", bbox_to_anchor=(0, 0.62))
b = ax[1]
oc = np.array(MR["optram_cycle_low_slope_by_ndvi"]["0.30 to 0.50"]); vc = np.array(MR["s1_vv_cycle_low_slope_by_ndvi"]["0.30 to 0.50"])
b.plot(m12, oc - oc[[4, 5]].mean(), "-o", ms=2.5, color="#d95f02", label="OPTRAM W"); b.axhline(0, color="#999", lw=0.5)
b.set_ylabel("W minus May–Jun", color="#d95f02"); b.set_ylim(-0.05, 0.30)
b2 = b.twinx(); b2.spines["right"].set_visible(True)
b2.plot(m12, vc - vc[[4, 5]].mean(), "-s", ms=2.5, color=BLUE); b2.set_ylabel("VV minus May–Jun (dB)", color=BLUE); b2.set_ylim(-0.2, 1.2)
b.set_xticks(m12); b.set_xticklabels(MON); b.set_title("b  NDVI 0.30–0.50")
c = ax[2]; X5 = X["X5_split_unclipped"]; k5 = list(X5.keys()); x5 = np.arange(len(k5))
c.bar(x5, [X5[k]["from_str"] for k in k5], 0.6, color="#e6550d", label="From STR")
c.bar(x5, [X5[k]["from_ndvi"] for k in k5], 0.6, color="#74c476", label="From NDVI")
c.plot(x5, [X5[k]["w_change"] for k in k5], "kD", ms=3, label="Net change"); c.axhline(0, color="#444", lw=0.6)
c.set_xticks(x5); c.set_xticklabels([l.replace("-", "–\n") if "-" in l else l.replace(" ", "\n") for l in k5], fontsize=6); c.set_xlabel("Record-mean NDVI class")
c.set_ylabel("Change in W (unclipped)"); c.legend(frameon=False, fontsize=5.8, loc="upper left"); c.set_title("c  STR and NDVI parts")
save(fig, "R_Fig05_water_checks")

# ---------------------------------------------------------------- Fig. 7
sc = pd.read_csv(SCENES); sc = sc[(sc.cs_cdf >= 0.60) & (sc.B12 > 0.01) & (sc.B12 < 1) & (sc.B8 > 0.01) & (sc.B4 > 0.005) & sc.ndvi.between(-0.2, 1)]
sc["month"] = pd.to_datetime(sc.date).dt.month
dr = pd.read_csv(REV / "mech2" / "b12_monthly_dose_response.csv")
fig, ax = plt.subplots(2, 2, figsize=(7.1, 5.8), gridspec_kw=dict(hspace=0.5, wspace=0.55))
a = ax[0, 0]
for st, col, nm in [("bare_flat", BARE, "Bare flat"), ("veg_flat", VEG, "Vegetated flat")]:
    g = dr[dr.stratum == st].sort_values("month")
    a.scatter(g.sza, 100 * g.b12_rel, s=34, color=col, zorder=3, label=nm, edgecolor="white", lw=0.5)
    for _, r in g.iterrows():
        bold = r.month in (3, 9)
        a.annotate(MON[int(r.month) - 1], (r.sza, 100 * r.b12_rel), ha="center", va="center", fontsize=5.5 if not bold else 6.5,
                   color="white", fontweight="bold", zorder=4)
    for m1, m2 in [(3, 9)]:
        p1, p2 = g[g.month == m1].iloc[0], g[g.month == m2].iloc[0]
        a.annotate("", (p2.sza, 100 * p2.b12_rel), (p1.sza, 100 * p1.b12_rel), arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
gg = dr[dr.stratum == "bare_flat"].sort_values("sza"); a.plot(gg.sza, 100 * gg.brdf_rel, "k--", lw=1, label="BRDF, sun angle only")
a.axhline(0, color="#999", lw=0.5); a.set_xlabel("Solar zenith angle at overpass (°)"); a.set_ylabel("B12 relative to May–Jun (%)")
a.set_title("a  B12 against sun angle"); a.legend(frameon=False, fontsize=6, loc="upper right")
b = ax[0, 1]; B = MT["B_spectral_shape"]
order = ["bare_flat", "cropland", "sparse_flat", "north_slope", "south_slope", "veg_flat"]
names = ["Bare\nflat", "Crop-\nland", "Sparse\nflat", "North\nslope", "South\nslope", "Veg.\nflat"]
xi = np.arange(6); w = 0.26
for j, (band, col) in enumerate([("B4", "#e41a1c"), ("B8", "#984ea3"), ("B12", "#ff7f00")]):
    b.bar(xi + (j - 1) * w, [100 * B[s][f"{band}_obs"] for s in order], w, color=col, label=band)
    b.scatter(xi + (j - 1) * w, [100 * B[s][f"{band}_brdf"] for s in order], marker="_", s=40, color="k", zorder=3,
              label="BRDF prediction" if j == 0 else None)
b.axhline(0, color="#444", lw=0.6); b.set_xticks(xi); b.set_xticklabels(names, fontsize=6)
b.set_ylabel("Dec–Jan relative to May–Jun (%)"); b.set_title("b  Change by band, observed and predicted")
b.legend(frameon=False, fontsize=6, ncol=2, loc="lower left")
c = ax[1, 0]; g = sc[sc.stratum == "veg_flat"].groupby("month").agg(ndvi=("ndvi", "median"), b12=("B12", "median"))
c.plot(m12, g.ndvi, "-o", ms=3, color=VEG, label="NDVI"); c.set_ylabel("NDVI", color=VEG)
c2 = c.twinx(); c2.spines["right"].set_visible(True); c2.plot(m12, g.b12, "-s", ms=3, color="#ff7f00"); c2.set_ylabel("B12 reflectance", color="#ff7f00")
c2.invert_yaxis()
for x0, x1 in [(0.5, 1.5), (11.5, 12.5)]: c.axvspan(x0, x1, color="#dbe7f3", alpha=0.6, lw=0, zorder=-1)
c.axvspan(8.5, 9.5, color="#fde0c5", alpha=0.6, lw=0, zorder=-1)
c.set_xticks(m12); c.set_xticklabels(MON); c.set_xlim(0.5, 12.5)
c.set_title("c  Vegetated flats: NDVI and B12 (axis inverted)")
dpanel = ax[1, 1]; E1 = UNC["E1_edge_form_scene_points"]; D = MT["D_sza_normalisation"]
forms = [("W_lin", "Linear", "#525252"), ("W_quad", "Quadratic", "#7f7f7f"), ("W_np", "Non-parametric", "#a6a6a6"),
         ("W_strat", "Stratum-specific", "#d0d0d0")]
w = 0.13
for j, (k, nm, col) in enumerate(forms):
    dpanel.bar(xi + (j - 2.5) * w, [E1[s][k]["excess"] for s in order], w, color=col, label=nm, edgecolor="#555", lw=0.3)
dpanel.bar(xi + 1.5 * w, [P1[s]["W_seas_strat"] for s in order], w, color="#1b9e77", label="Season-specific within stratum")
dpanel.bar(xi + 2.5 * w, [D[s]["excess_sza_normalised"] for s in order], w, color="#4393c3", label="Linear, sun-normalized")
dpanel.axhline(0, color="#444", lw=0.6); dpanel.set_xticks(xi); dpanel.set_xticklabels(names, fontsize=6)
dpanel.set_ylabel("Winter excess, W"); dpanel.set_title("d  Excess under different edges")
dpanel.legend(frameon=False, fontsize=5.4, loc="upper left", title="Same edges all year (grey)", title_fontsize=5.4)
save(fig, "R_Fig07_optical_sources")
print("figures written to", OUT)
