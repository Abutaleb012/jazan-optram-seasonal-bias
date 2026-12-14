"""Revised Paper 1 figures (after review).

Usage: python make_revision_figures.py <assessment_dir> <out_dir> <revision_dir> <dyn_agri> <gee_exports> <edge_samples.csv>
"""
import sys, json
from pathlib import Path
SRC, OUTD, REV, DA, GEE, SAMPLES = sys.argv[1:7]
sys.argv = [sys.argv[0], SRC, OUTD]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *  # noqa
from matplotlib.patches import FancyBboxPatch
import importlib.util
REV, DA, GEE = Path(REV), Path(DA), Path(GEE)
spec = importlib.util.spec_from_file_location("dyn", str(Path(__file__).resolve().parents[1] / "scripts" / "03_analyze_wetness_dynamics.py"))
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)
RES = json.load(open(REV / "revision_results.json"))
SLOPE = rd("slope.tif"); STEEP = INSIDE & (SLOPE > 8); STEEP_COL = "#ececec"
MON = "JFMAMJJASOND"
TCOL = {"Coastal plain": "#1b9e77", "Inland plain": "#7570b3", "Foothills": "#d95f02", "Mountains": "#e7298a"}

def rdo(p):
    with rasterio.open(p) as s:
        a = s.read().astype("float32")
    a[a == -9999] = np.nan
    return a[0] if a.shape[0] == 1 else a
def steep(ax):
    ax.imshow(np.where(STEEP, 1.0, np.nan), extent=EXT, cmap=mcolors.ListedColormap([STEEP_COL]), zorder=2.5, interpolation="nearest")
def steep_handle(): return mpatches.Patch(fc=STEEP_COL, ec="#bbbbbb", lw=0.4, label="Slope > 8° (not analyzed)")
def edge_vals(e, n): return e["dry_i"] + e["dry_s"] * n, e["wet_i"] + e["wet_s"] * n

# ------------------------------------------------------------- Fig 3: the trapezoid moves with the season
E = RES["edges"]; df = pd.read_csv(SAMPLES)
df = df[(df.ndvi >= 0.02) & (df.ndvi <= 0.8) & (df.str > 0) & (df.str < 50)]
ser = pd.read_csv(DA / "regional_monthly_series.csv")
rain_c = ser.groupby("month").rain_mm_mean.mean().values
fig = plt.figure(figsize=(7.1, 5.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.42, wspace=0.28)
a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
hb = a.hexbin(df.ndvi, df["str"], gridsize=70, extent=(0, 0.8, 0, 4.5), bins="log", cmap="Greys", mincnt=1, lw=0)
xx = np.linspace(0.02, 0.8, 30)
for key, col, lab in [("pooled", "k", "Pooled (all months)")]:
    d, w = edge_vals(E[key], xx); a.plot(xx, d, color=col, lw=1.2); a.plot(xx, w, color=col, lw=1.2, label=lab)
a.set_xlim(0, 0.8); a.set_ylim(0, 4.5); a.set_xlabel("NDVI"); a.set_ylabel("STR")
a.set_title("a  Pooled trapezoid, 135,682 samples", loc="left"); a.legend(loc="upper left", frameon=False, fontsize=6.5)
cb = fig.colorbar(hb, ax=a, pad=0.02, aspect=25); cb.set_label("Samples (log)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
w_ = df.month.isin([11, 12, 1, 2])
b.scatter(df.ndvi[~w_].sample(6000, random_state=1), df["str"][~w_].sample(6000, random_state=1), s=1, c="#e6a76b", alpha=0.25, lw=0, rasterized=True)
b.scatter(df.ndvi[w_].sample(6000, random_state=1), df["str"][w_].sample(6000, random_state=1), s=1, c="#5b8fc7", alpha=0.25, lw=0, rasterized=True)
for key, col, lab in [("nonwinter", "#b35806", "Mar to Oct"), ("winter_NovFeb", "#1f4e8c", "Nov to Feb")]:
    d, w = edge_vals(E[key], xx); b.plot(xx, d, color=col, lw=1.4); b.plot(xx, w, color=col, lw=1.4, label=lab)
b.set_xlim(0, 0.8); b.set_ylim(0, 4.5); b.set_xlabel("NDVI"); b.set_ylabel("STR")
b.set_title("b  Edges fitted by season", loc="left"); b.legend(loc="upper left", frameon=False, fontsize=6.5, title="Edge fit", title_fontsize=6.5)
bm = E["by_month"]; m = np.arange(1, 13)
c2 = c.twinx(); c2.bar(m, rain_c, color="#c6dbef", width=0.6, zorder=0); c2.set_ylabel("Rainfall (mm per month)", fontsize=7, color="#4a7aa8")
c2.tick_params(axis="y", labelsize=6.5, colors="#4a7aa8"); c.set_zorder(c2.get_zorder() + 1); c.patch.set_visible(False)
for n, ls in [(0.05, "--"), (0.40, "-")]:
    dry = [bm[str(k)]["dry_i"] + bm[str(k)]["dry_s"] * n for k in m]
    c.plot(m, dry, ls, color="#8c510a", marker="o", ms=3, lw=1.2, label=f"Dry edge at NDVI {n:.2f}")
c.set_xticks(m); c.set_xticklabels(list(MON)); c.set_ylabel("STR of the dry edge"); c.set_xlim(0.5, 12.5)
c.axvspan(0.5, 2.5, color="#dbe7f3", alpha=0.45, lw=0, zorder=-1); c.axvspan(10.5, 12.5, color="#dbe7f3", alpha=0.45, lw=0, zorder=-1)
c.set_title("c  Dry edge fitted month by month: it rises in winter only where vegetation is present", loc="left")
c.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.5)
save(fig, "R_Fig03_seasonal_trapezoid")

# ------------------------------------------------------------- Fig 4: winter excess diagnostics
t4 = pd.read_csv(REV / "table4_winter_excess_by_class.csv")
exm = rdo(REV / "winter_excess_vs_mayjun.tif")
bc = pd.read_csv(REV / "bare_soil_control.csv")
fig = plt.figure(figsize=(7.1, 4.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1], hspace=0.45, wspace=0.28)
a = fig.add_subplot(gs[:, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, 1])
basemap(a); im = show(a, exm, cmc.vik, -0.4, 0.4)
cbar(fig, im, a, "Winter excess (Dec–Jan minus May–Jun OPTRAM)", extend="both", orientation="horizontal", fraction=0.04)
a.set_title("a  Winter excess, all terrain", loc="left")
xc = [0.075, 0.225, 0.40, 0.60]
for tc, col in TCOL.items():
    s = t4[(t4.domain == "all terrain") & (t4.terrain == tc)]
    b.errorbar(xc, s.excess_mj_median, yerr=[s.excess_mj_median - s.excess_mj_q25, s.excess_mj_q75 - s.excess_mj_median],
               color=col, marker="o", ms=3.5, lw=1.1, capsize=2, label=tc)
b.axhline(0, color="#888", lw=0.5); b.set_xticks(xc); b.set_xticklabels(["< 0.15", "0.15–0.30", "0.30–0.50", "> 0.50"])
b.set_xlabel("Record-mean NDVI class"); b.set_ylabel("Winter excess (median, IQR)"); b.set_ylim(-0.02, 0.5)
b.set_title("b  The excess grows with vegetation", loc="left"); b.legend(frameon=False, fontsize=6.2, loc="upper left")
asp = bc[bc.group.str.startswith("slope")]
lab = [g.split(", ")[1].replace("-facing", "") for g in asp.group]
xi = np.arange(len(lab))
c.bar(xi - 0.18, asp.bare_median, 0.34, color="#bfa27a", label="Bare (NDVI < 0.10)")
c.bar(xi + 0.18, asp.veg_median, 0.34, color="#4d9221", label="Vegetated (NDVI ≥ 0.30)")
c.set_xticks(xi); c.set_xticklabels([f"{l}-facing" for l in lab]); c.set_ylabel("Winter excess (median)")
c.set_title("c  Slopes > 12°, by aspect", loc="left"); c.legend(frameon=False, fontsize=6.2)
save(fig, "R_Fig04_winter_excess_diagnostics")

# ------------------------------------------------------------- Fig 5: evaluation against SMAP and rainfall
blk = rdo(DA / "smap_block_corr_anom.tif"); rbr = rdo(DA / "rain_corr_best_r.tif")
v = np.load(REV / "regional_series_variants.npz")
yrs, mon = v["years"], v["mon"]
def anom(x): return x - np.array([np.nanmean(x[mon == k]) for k in range(1, 13)])[mon - 1]
oa, sa = anom(v["original"]), anom(v["smap"])
fig = plt.figure(figsize=(7.1, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.0], wspace=0.5)
a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1]); c = fig.add_subplot(gs[2])
basemap(a, scalebar=False); steep(a); im = show(a, rbr, cmc.vik, -0.6, 0.6)
cbar(fig, im, a, "r with rainfall (best lag 0–2 mo)", orientation="horizontal", fraction=0.05)
a.set_title("a  Rainfall coupling", loc="left")
basemap(b, scalebar=False); steep(b); im = show(b, blk, cmc.vik, -0.6, 0.6)
cbar(fig, im, b, "r with SMAP (11 km blocks)", orientation="horizontal", fraction=0.05)
b.set_title("b  SMAP agreement", loc="left")
win = np.isin(mon, [12, 1, 2]); a24 = (yrs == 2024) & (mon == 8)
c.scatter(sa[~win & ~a24], oa[~win & ~a24], s=12, c="#e08214", ec="k", lw=0.25, label="Mar to Nov")
c.scatter(sa[win], oa[win], s=12, c="#2166ac", ec="k", lw=0.25, label="Dec to Feb")
c.scatter(sa[a24], oa[a24], s=26, marker="D", c="#e08214", ec="k", lw=0.5, label="Aug 2024")
c.axhline(0, color="#999", lw=0.4); c.axvline(0, color="#999", lw=0.4)
c.set_xlabel("SMAP anomaly (m³ m⁻³)"); c.set_ylabel("OPTRAM anomaly")
c.legend(frameon=False, fontsize=6, loc="upper left")
c.set_title("c  Regional monthly anomalies", loc="left")
save(fig, "R_Fig05_evaluation")

# ------------------------------------------------------------- Fig 6: correction variants
HL = pd.DataFrame(RES["headline_variants"]).set_index("label")
AN = {d["label"]: d for d in json.load(open(REV / "dry_edge_anchor_results.json"))}
va = np.load(REV / "regional_series_anchor.npz")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.25]))
m = np.arange(1, 13)
series = [(v["original"], "k", "Pooled edges"), (v["season-specific_edges"], "#1f78b4", "Season-specific edges (20 m)"),
          (va["anchored"], "#6a3d9a", "Month-specific dry edge")]
for x, col, lab in series:
    a.plot(m, [np.nanmean(x[mon == k]) for k in m], color=col, marker="o", ms=3, lw=1.2, label=lab)
a2 = a.twinx(); a2.plot(m, [np.nanmean(v["smap"][mon == k]) for k in m], color="#33a02c", ls=":", lw=1.4, label="SMAP (right axis)")
a2.set_ylabel("SMAP (m³ m⁻³)", color="#33a02c", fontsize=7); a2.tick_params(axis="y", colors="#33a02c", labelsize=6.5)
a.set_xticks(m); a.set_xticklabels(list(MON)); a.set_ylabel("Regional median OPTRAM"); a.set_ylim(0.15, 0.56)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6, loc="upper left")
a.set_title("a  Seasonal cycle, low-slope terrain", loc="left")
mets = [("SMAP r", "smap_r_regional", "smap_r"), ("SMAP r\n(no Aug\n2024)", "smap_r_regional_excl_aug2024", "smap_r_no_aug2024"),
        ("Cells\npeaking\nDec–Jan", "peak_decjan", "peak_decjan"),
        ("Excess,\nNDVI\n≥ 0.30", "winter_excess_mj_veg", "excess_veg"), ("Excess,\nNDVI\n< 0.10", "winter_excess_mj_bare", "excess_bare")]
var = [("Pooled edges", lambda k1, k2: HL.loc["original", k1], "#555555"),
       ("Dec–Feb removed", lambda k1, k2: HL.loc["Dec-Feb removed everywhere", k1], "#a6cee3"),
       ("Season-specific edges", lambda k1, k2: HL.loc["season-specific edges", k1], "#1f78b4"),
       ("Month-specific dry edge", lambda k1, k2: AN["dry-edge anchored (month-specific dry edge)"][k2], "#6a3d9a")]
xi = np.arange(len(mets))
for j, (nm, f, cl) in enumerate(var):
    vals = [f(k1, k2) for _, k1, k2 in mets]
    vals = [x if np.isfinite(x) else np.nan for x in vals]
    b.bar(xi + (j - 1.5) * 0.2, vals, 0.19, color=cl, label=nm)
b.axhline(0, color="k", lw=0.5); b.set_xticks(xi); b.set_xticklabels([t for t, _, _ in mets], fontsize=6)
b.set_ylabel("r, share of cells, or OPTRAM"); b.set_ylim(-0.12, 0.7)
b.legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
b.set_title("b  Corrections compared", loc="left")
save(fig, "R_Fig06_correction")

# ------------------------------------------------------------- Fig 7: Jazan wetness dynamics on low-slope terrain
sc = RES["seasonal_cycle_low_slope"]
pk = rdo(DA / "peak_month.tif"); wm = rdo(DA / "wet_months_per_year.tif"); wg = rdo(DA / "wetgreen_months_per_year.tif")
fig = plt.figure(figsize=(7.1, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[0.7, 1.25], hspace=0.12, wspace=0.12)
a = fig.add_subplot(gs[0, :])
for tc, col in TCOL.items():
    a.plot(m, sc[tc]["median"], color=col, marker="o", ms=3, lw=1.2, label=f"{tc} ({sc[tc]['cells']:,} cells)")
a.set_xticks(m); a.set_xticklabels(list(MON)); a.set_ylabel("Median OPTRAM"); a.set_xlim(0.6, 12.4)
a.legend(frameon=False, fontsize=6.2, ncol=4, loc="upper center"); a.set_ylim(0.1, 0.72)
a.set_title("a  Seasonal cycle by terrain class, slope ≤ 8° only", loc="left")
b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1]); d = fig.add_subplot(gs[1, 2])
for ax_ in (b, c, d): basemap(ax_, scalebar=(ax_ is b)); steep(ax_)
im = show(b, pk, "twilight_shifted", 0.5, 12.5)
cb = cbar(fig, im, b, "Peak month", orientation="horizontal", fraction=0.05); cb.set_ticks(range(1, 13)); cb.set_ticklabels(list(MON))
b.set_title("b  Month of peak wetness", loc="left")
nb = mcolors.BoundaryNorm([0, 1, 2, 3, 6, 9, 12], 256)
im = show(c, wm, cmc.devon_r, None, None, norm=nb); cbar(fig, im, c, "Months per year with OPTRAM ≥ 0.5", orientation="horizontal", fraction=0.05)
c.set_title("c  Wet months", loc="left")
nb2 = mcolors.BoundaryNorm([0, 0.5, 1, 2, 3, 6], 256)
im = show(d, wg, cmc.bamako_r, None, None, norm=nb2); cbar(fig, im, d, "Months per year also NDVI ≥ 0.25", orientation="horizontal", fraction=0.05)
d.set_title("d  Wet and green months", loc="left")
for ax_ in (c, d): ax_.set_yticklabels([])
save(fig, "R_Fig07_dynamics_low_slope")

# ------------------------------------------------------------- Fig 8: trend with FDR control
tr = rdo(REV / "trend_sen_low_slope.tif"); sg = rdo(REV / "trend_fdr_significant.tif")
ann = RES["annual_mean_anomaly"]
fig = plt.figure(figsize=(7.1, 3.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.25)
a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
basemap(a); steep(a)
im = show(a, np.where(sg == 1, tr, np.nan), cmc.vik_r, -0.02, 0.02)
a.imshow(np.where(INSIDE & (sg == 0), 1.0, np.nan), extent=EXT, cmap=mcolors.ListedColormap(["#d9d9d9"]), zorder=2.6, interpolation="nearest")
cbar(fig, im, a, "Sen slope of OPTRAM anomalies (per year)", extend="both", orientation="horizontal", fraction=0.05)
a.legend(handles=[mpatches.Patch(fc="#d9d9d9", label="Not significant (FDR 5%)"), steep_handle()], loc="upper left", fontsize=5.8, frameon=True, framealpha=0.9)
a.set_title("a  Significant trends after FDR control", loc="left")
yy = sorted(int(k) for k in ann); vals = [ann[str(k)] for k in yy]
bars = b.bar(yy, vals, color=["#2166ac" if x > 0 else "#b2182b" for x in vals], width=0.65)
bars[-1].set_hatch("////"); bars[-1].set_alpha(0.6)
b.axhline(0, color="k", lw=0.5); b.set_ylabel("Mean OPTRAM anomaly (regional median)"); b.set_xticks(yy)
b.set_xticklabels([str(k) if k < 2026 else "2026\n(Jan–Nov)" for k in yy], fontsize=6.5)
b.set_title("b  Annual anomaly, low-slope terrain", loc="left")
save(fig, "R_Fig08_trend")
# Fig. 2 (workflow) is drawn by make_fig2_workflow.py; Fig. 9 by make_fig9.py.
