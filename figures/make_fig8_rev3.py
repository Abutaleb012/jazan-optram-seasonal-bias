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
spec = importlib.util.spec_from_file_location("dyn", "/home/claude/gee/03_analyze_wetness_dynamics.py")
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

# ------------------------------------------------------------- Fig 6: correction variants
HL = pd.DataFrame(RES["headline_variants"]).set_index("label")
AN = {d["label"]: d for d in json.load(open(REV / "dry_edge_anchor_results.json"))}
va = np.load(REV / "regional_series_anchor.npz")
v = np.load(REV / "regional_series_variants.npz"); mon = v["mon"]
fig, a = plt.subplots(figsize=(4.2, 3.2))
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
a.set_title("Seasonal cycle, low-slope terrain", loc="left")
save(fig, "R_Fig08_correction")
