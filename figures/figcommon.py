"""Publication figures for:
Satellite-Derived Surface Wetness Dynamics and Multi-Criteria Agricultural
Land Suitability Assessment in Jazan, Saudi Arabia.

Reads the audited assessment package (250 m UTM 38N grid) and writes
300 dpi PNG + PDF figures. Usage: python make_figures.py <data_dir> <out_dir> <naturalearth_shp>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import shapes
from shapely.geometry import shape, box
from shapely.ops import unary_union
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib_scalebar.scalebar import ScaleBar
from cmcrameri import cm as cmc

D, OUT, NE = Path(sys.argv[1]), Path(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else None)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42,
})
NODATA_GRAY = "#d9d9d9"
CROPS = ["mango", "papaya", "sorghum", "sesame"]
CROP_COL = {"mango": "#E69F00", "papaya": "#CC79A7", "sorghum": "#0072B2", "sesame": "#009E73"}
SRC = "Data: Copernicus Sentinel-2 (RasterFlow annual medians), CHIRPS v3.0, NASA POWER, ISRIC SoilGrids, ESA WorldCover 2021, Copernicus DEM, OSM/Overture (ODbL)."
PROJ = "WGS 84 / UTM zone 38N (EPSG:32638), 250 m grid."


def rd(name):
    with rasterio.open(D / name) as d:
        a = d.read(1).astype("float32")
        nd = d.nodata
    a[a == nd] = np.nan
    return a


with rasterio.open(D / "elevation.tif") as d:
    TR, H, W, CRS = d.transform, d.height, d.width, d.crs
EXT = [TR.c, TR.c + W * TR.a, TR.f + H * TR.e, TR.f]
ELEV = rd("elevation.tif")
INSIDE = np.isfinite(ELEV)

# Study boundary from the inside mask (the mask the analysis used)
polys = [shape(g) for g, v in shapes(INSIDE.astype("uint8"), mask=INSIDE, transform=TR) if v == 1]
BOUND = gpd.GeoSeries([unary_union(polys)], crs=CRS)
# Display window: crop to the boundary with a margin
bx0, by0, bx1, by1 = BOUND.total_bounds
PAD = 6000
VIEW = (bx0 - PAD, bx1 + PAD, by0 - PAD, by1 + PAD)

# Hillshade
def hillshade(z, az=315, alt=45, cell=250.0, zf=3.0):
    z = np.where(np.isfinite(z), z, np.nanmin(z))
    gy, gx = np.gradient(z * zf, cell)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, al = np.radians(360 - az + 90), np.radians(alt)
    hs = np.sin(al) * np.sin(slope) + np.cos(al) * np.cos(slope) * np.cos(a - aspect)
    return np.clip(hs, 0, 1)
HS = hillshade(ELEV)

TO_UTM = Transformer.from_crs(4326, CRS, always_xy=True)
TO_LL = Transformer.from_crs(CRS, 4326, always_xy=True)
TOWNS = {"Jazan": (42.551, 16.889), "Sabya": (42.626, 17.150), "Abu Arish": (42.832, 16.969),
         "Samtah": (42.944, 16.596), "Ad Darb": (42.253, 17.722)}


def graticule(ax, step=0.5):
    x0, x1, y0, y1 = VIEW
    lon_min, lat_min = TO_LL.transform(x0, y0)
    lon_max, lat_max = TO_LL.transform(x1, y1)
    lons = np.arange(np.floor(lon_min / step) * step, lon_max + step, step)
    lats = np.arange(np.floor(lat_min / step) * step, lat_max + step, step)
    xt, xl, yt, yl = [], [], [], []
    for lo in lons:
        la = np.linspace(lat_min - 1, lat_max + 1, 50)
        x, y = TO_UTM.transform(np.full_like(la, lo), la)
        ax.plot(x, y, color="#9a9a9a", lw=0.3, ls=(0, (2, 2)), zorder=6)
        xb, _ = TO_UTM.transform(lo, TO_LL.transform(x0, y0)[1])
        if x0 < xb < x1:
            xt.append(xb); xl.append(f"{lo:.1f}°E")
    for la in lats:
        lo = np.linspace(lon_min - 1, lon_max + 1, 50)
        x, y = TO_UTM.transform(lo, np.full_like(lo, la))
        ax.plot(x, y, color="#9a9a9a", lw=0.3, ls=(0, (2, 2)), zorder=6)
        _, yb = TO_UTM.transform(TO_LL.transform(x0, y0)[0], la)
        if y0 < yb < y1:
            yt.append(yb); yl.append(f"{la:.1f}°N")
    ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_yticks(yt); ax.set_yticklabels(yl, rotation=90, va="center")
    ax.tick_params(length=2, pad=1.5)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)


def north_arrow(ax, x=0.93, y=0.90, size=0.07):
    ax.annotate("N", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                ha="center", va="center", fontsize=8, fontweight="bold",
                arrowprops=dict(facecolor="black", width=2.2, headwidth=7, headlength=6), zorder=20)


def basemap(ax, shade=True, grat=True, scalebar=True, arrow=False):
    ax.set_facecolor("white")
    if shade:
        hs = np.where(INSIDE, HS, np.nan)
        ax.imshow(hs, extent=EXT, cmap="gray", vmin=0, vmax=1.2, alpha=0.35, zorder=1, interpolation="nearest")
    if grat:
        graticule(ax)
    BOUND.boundary.plot(ax=ax, color="#333333", lw=0.5, zorder=8)
    if scalebar:
        ax.add_artist(ScaleBar(1, "m", location="lower left", length_fraction=0.25, width_fraction=0.012,
                               font_properties={"size": 6.5}, box_alpha=0.7, border_pad=0.4, scale_loc="top"))
    if arrow:
        north_arrow(ax)
    ax.set_aspect("equal")


def show(ax, arr, cmap, vmin, vmax, alpha=1.0, nodata=True, norm=None):
    """Raster with NoData-inside-boundary painted neutral grey (never the ramp's low end)."""
    if nodata:
        nd = np.where(INSIDE & ~np.isfinite(arr), 1.0, np.nan)
        ax.imshow(nd, extent=EXT, cmap=mcolors.ListedColormap([NODATA_GRAY]), zorder=2, interpolation="nearest")
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    return ax.imshow(np.where(INSIDE, arr, np.nan), extent=EXT, cmap=cmap, alpha=alpha, zorder=3,
                     interpolation="nearest", **kw)


def cbar(fig, im, ax, label, extend="neither", **kw):
    opts = dict(shrink=0.78, pad=0.09 if kw.get("orientation") == "horizontal" else 0.02, aspect=22); opts.update(kw)
    cb = fig.colorbar(im, ax=ax, extend=extend, **opts)
    cb.set_label(label, fontsize=7); cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
    return cb


def tag(ax, s, x=0.02, y=0.98):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", zorder=30,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def nodata_handle():
    return mpatches.Patch(fc=NODATA_GRAY, ec="none", label="No data / not scored")


def save(fig, name):
    for ax_ in fig.axes:
        if "[metre]" in ax_.get_xlabel() or "[degree]" in ax_.get_xlabel(): ax_.set_xlabel("")
        if "[metre]" in ax_.get_ylabel() or "[degree]" in ax_.get_ylabel(): ax_.set_ylabel("")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", name, flush=True)


def footnote(fig, text, y=0.0):
    fig.text(0.01, y, text, fontsize=5.8, color="#555555", ha="left", va="top", wrap=True)


