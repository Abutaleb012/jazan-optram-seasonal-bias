"""Paper 1 Fig 1 (study area, terrain classes, analysis mask) and Fig 2 (workflow).
Usage: python make_paper1_extra_figs.py <src_dir> <out_dir> <naturalearth_shp>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NE_SHP = sys.argv[3]; sys.argv = sys.argv[:3]
from figcommon import *
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors

slope = rd("slope.tif"); el = ELEV
cls = np.full(el.shape, np.nan)
cls[(el < 100) & (slope < 2)] = 0
cls[(el >= 100) & (el < 400) & (slope < 4)] = 1
cls[(el >= 400) & (el < 1000)] = 2
cls[el >= 1000] = 3
cls[INSIDE & np.isnan(cls)] = 4
cols = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a", "#cfcfcf"]
labs = ["Coastal plain (< 100 m, slope < 2°)", "Inland plain (100–400 m, slope < 4°)",
        "Foothills (400–1,000 m)", "Mountains (> 1,000 m)", "Other plain cells (steeper than class rule)"]
area = [np.sum(cls == i) * 0.0625 for i in range(5)]

fig = plt.figure(figsize=(7.1, 6.2))
ax = fig.add_axes([0.04, 0.06, 0.58, 0.88])
basemap(ax, arrow=True)
ax.imshow(np.where(INSIDE, cls, np.nan), extent=EXT, cmap=mcolors.ListedColormap(cols), vmin=-0.5, vmax=4.5,
          alpha=0.72, zorder=3, interpolation="nearest")
steep = np.where(INSIDE & (slope > 8), 1.0, np.nan)
ax.imshow(steep, extent=EXT, cmap=mcolors.ListedColormap(["#1a1a1a"]), alpha=0.45, zorder=4, interpolation="nearest")
for n, (lo, la) in TOWNS.items():
    x, y = TO_UTM.transform(lo, la)
    ax.plot(x, y, "o", ms=3.2, mfc="black", mec="white", mew=0.6, zorder=12)
    ax.text(x + 2500, y + 1500, n, fontsize=6.5, zorder=12,
            path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="white")])
ax.text(*TO_UTM.transform(42.05, 17.45), "Red Sea", fontsize=7, style="italic", color="#3a6d8c", rotation=-55)
handles = [mpatches.Patch(fc=c, ec="none", alpha=0.72, label=f"{l}: {a:,.0f} km²") for c, l, a in zip(cols, labs, area)]
handles.append(mpatches.Patch(fc="#1a1a1a", alpha=0.45, ec="none", label=f"Darkened: slope > 8°, outside agricultural terrain: {np.sum(INSIDE & (slope > 8))*0.0625:,.0f} km²"))
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.635, 0.08), fontsize=6.2, frameon=False,
           title="Terrain classes", title_fontsize=7, alignment="left")
world = gpd.read_file(NE_SHP)
ia = fig.add_axes([0.66, 0.56, 0.32, 0.38]); ia.set_facecolor("#dbe9f4")
world.plot(ax=ia, fc="#f4f1ea", ec="#999999", lw=0.3)
nm = "name" if "name" in world.columns else "NAME"
world[world[nm] == "Saudi Arabia"].plot(ax=ia, fc="#e6dccb", ec="#555555", lw=0.5)
BOUND.to_crs(4326).plot(ax=ia, fc="#d7301f", ec="#d7301f", lw=0.6)
ia.set_xlim(34, 56); ia.set_ylim(12, 33); ia.set_aspect("equal")
ia.tick_params(labelsize=5.5, length=1.5, pad=1)
ia.set_xticks([35, 45, 55]); ia.set_xticklabels(["35°E", "45°E", "55°E"])
ia.set_yticks([15, 25]); ia.set_yticklabels(["15°N", "25°N"])
ia.text(44.2, 24.0, "SAUDI\nARABIA", fontsize=5.5, ha="center", color="#555")
ia.text(47.5, 15.3, "YEMEN", fontsize=5, ha="center", color="#555")
ia.text(38.5, 19.5, "Red\nSea", fontsize=5, style="italic", color="#3a6d8c", ha="center")
save(fig, "P1_Fig01_study_area_terrain")

# ---------------------------------------------------------------- workflow
fig, ax = plt.subplots(figsize=(7.1, 5.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")
C_IN, C_PR, C_OUT, C_EV = "#deebf7", "#e5f5e0", "#fee6ce", "#efedf5"
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#444", lw=0.7))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.4, fontweight="bold")
    ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.3, linespacing=1.35)
def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.8, mutation_scale=8))
box(2, 60, 30, 14, "Sentinel-2 L2A", "2A, 2B, 2C; Jan 2019 to Nov 2026\nCloud Score+ cs_cdf ≥ 0.60", C_IN)
box(35, 60, 30, 14, "Terrain and land cover", "Copernicus DEM, slope\nESA WorldCover 2021\nAgricultural mask: slope ≤ 8°", C_IN)
box(68, 60, 30, 14, "Independent data", "CHIRPS v3 rainfall\nSMAP L4 surface soil moisture\nSentinel-1 GRD, ascending", C_IN)
box(2, 40, 30, 15, "1  Monthly composites", "NDVI and STR per scene\nCalendar-month median\n20 m → 250 m; 95 months", C_PR)
box(2, 20, 30, 15, "2  Pooled trapezoid", "135,682 samples, all months\n5th/95th STR per NDVI bin\nTheil-Sen dry and wet edges", C_PR)
box(2, 1, 30, 14, "3  OPTRAM wetness", "One trapezoid for all months\nW from 0 to 1, time-comparable", C_PR)
box(35, 1, 30, 30, "4  Dynamics metrics", "Monthly climatology\nPeak month, amplitude\nWet and wet-green months\nOne-month summer retention\nSen slope, Mann-Kendall\n(lag-1 corrected)", C_OUT)
box(68, 34, 30, 21, "5  Evaluation", "Rainfall lag correlation\n(0 to 2 months, per cell)\nSMAP block correlation\n(11 km blocks)", C_EV)
box(68, 1, 30, 26, "6  Winter maximum", "Excess by NDVI and\nterrain class\nAspect and cropland tests\nSentinel-1 VV and VH\nmonthly climatology", C_EV)
arr(17, 59.5, 17, 55.6); arr(17, 39.5, 17, 35.6); arr(17, 19.5, 17, 15.6)
arr(32.6, 8, 34.4, 8)
arr(50, 59.5, 50, 31.6)
arr(83, 59.5, 83, 55.6)
arr(65.6, 24, 67.4, 40)
arr(65.6, 12, 67.4, 12)
arr(83, 33.5, 83, 27.6)
fig.savefig(OUT / "P1_Fig02_workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT / "P1_Fig02_workflow.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)
print("saved workflow")
