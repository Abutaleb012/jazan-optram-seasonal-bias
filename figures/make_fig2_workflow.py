"""Fig. 2 (revision 1): study workflow, redrawn as a clean three-tier flowchart."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({"font.family": "Inter", "font.size": 5.4})
import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")  # usage: python make_fig2_workflow.py OUT_DIR

INK, LINE = "#1f2a33", "#5f6b75"
PH = {"input": ("#5b6770", "#f3f5f7"), "retr": ("#2f6496", "#eef4fa"), "diag": ("#b35d14", "#fcf3ea"),
      "syn": ("#2e7d4f", "#edf7f0"), "out": ("#26323c", "#26323c")}

fig, ax = plt.subplots(figsize=(7.1, 3.85))
ax.set_xlim(0, 100); ax.set_ylim(1.5, 56.5); ax.axis("off")


def card(x, y, w, h, phase, title, lines, num=None, head=3.9, fs_body=5.3, fs_title=5.9):
    hc, bc = PH[phase]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=bc, ec=hc, lw=0.9, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - head), w, head, boxstyle="round,pad=0,rounding_size=0.9", fc=hc, ec=hc, lw=0.9, zorder=3))
    ax.add_patch(plt.Rectangle((x, y + h - head), w, head / 2, fc=hc, ec="none", zorder=3))   # square lower corners of header
    tx = x + 1.4
    if num is not None:
        ax.add_patch(Circle((x + 2.4, y + h - head / 2), 1.25, fc="white", ec="none", zorder=4))
        ax.text(x + 2.4, y + h - head / 2 - 0.05, str(num), ha="center", va="center", fontsize=5.6, fontweight="bold", color=hc, zorder=5)
        tx = x + 4.4
    ax.text(tx, y + h - head / 2, title, ha="left", va="center", fontsize=fs_title, fontweight="bold", color="white", zorder=5)
    yy = y + h - head - 2.0
    for ln in lines:
        cont = ln.startswith("   ")
        if not cont:
            ax.text(x + 1.4, yy, "•", ha="left", va="center", fontsize=fs_body, color=hc, zorder=5)
        ax.text(x + 2.9, yy, ln.strip(), ha="left", va="center", fontsize=fs_body, color=INK, zorder=5)
        yy -= 2.05 if cont or (lines.index(ln) + 1 < len(lines) and lines[lines.index(ln) + 1].startswith("   ")) else 2.35


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=LINE, zorder=1,
                                 shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- geometry
W, G, X0 = 18.0, 2.4, 0.2
xs = [X0 + i * (W + G) for i in range(5)]
yP, hP = 14.5, 20.0          # process row
yI, hI = 42.5, 12.6          # input row
yO, hO = 3.0, 7.6            # output row

# ---------------------------------------------------------------- inputs
card(xs[0], yI, xs[1] + W - xs[0], hI, "input", "Sentinel-2 L2A (2A, 2B, 2C), 2019 to 2026",
     ["Cloud Score+ \u2265 0.60; water masked (MNDWI \u2265 0)", "NDVI and STR per scene at 20 m", "95 monthly median composites"])
card(xs[2], yI, W, hI, "input", "Terrain and land cover",
     ["Copernicus DEM, 30 m", "Slope, aspect, terrain", "ESA WorldCover 2021"])
card(xs[3], yI, xs[4] + W - xs[3], hI, "input", "Independent data",
     ["SMAP L4, ERA5-Land, CHIRPS v3", "Sentinel-1 VV and VH, ascending", "Sentinel-2 scenes at 720 fixed points"])

# ---------------------------------------------------------------- process steps
steps = [
    ("retr", "Trapezoid edges", ["Pooled: 95 months", "Seasonal: Nov\u2013Feb", "   vs Mar\u2013Oct", "Monthly dry edge",
                                 "5th/95th percentile", "   (1st, 10th tested)"]),
    ("retr", "OPTRAM wetness", ["W from STR, NDVI", "   at 20 m", "Mean to 250 m", "Pooled record", "Five variants"]),
    ("diag", "Winter excess", ["Dec\u2013Jan minus", "   May\u2013Jun W", "NDVI \u00d7 terrain class", "Bare-soil control",
                               "Cropland vs other", "Aspect, slopes > 12\u00b0"]),
    ("diag", "Mechanism tests", ["Sentinel-1 VV, VH", "SMAP, ERA5-Land", "CHIRPS rainfall", "B12 at fixed points",
                                 "STR / NDVI split", "Bootstrap intervals"]),
    ("syn", "Robust products", ["Compare variants", "Stable metrics kept", "Peak month",
                                "Wet and wet-green", "   months", "Sen\u2013MK trends, FDR"]),
]
for i, (ph, t, ln) in enumerate(steps):
    card(xs[i], yP, W, hP, ph, t, ln, num=i + 1)

# phase labels above the process row
for (a, b, lab, ph) in [(0, 1, "RETRIEVAL", "retr"), (2, 3, "DIAGNOSIS", "diag"), (4, 4, "SYNTHESIS", "syn")]:
    xa, xb = xs[a], xs[b] + W
    yb = yP + hP + 1.6
    ax.plot([xa + 0.6, xb - 0.6], [yb, yb], color=PH[ph][0], lw=1.6, solid_capstyle="round", zorder=1)
    ax.text((xa + xb) / 2, yb + 1.25, lab, ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PH[ph][0])

# ---------------------------------------------------------------- outputs
hc = PH["out"][0]
ax.add_patch(FancyBboxPatch((xs[0], yO), xs[4] + W - xs[0], hO, boxstyle="round,pad=0,rounding_size=0.9", fc="#f6f7f8", ec=hc, lw=0.9, zorder=2))
ax.add_patch(FancyBboxPatch((xs[0], yO), 12.0, hO, boxstyle="round,pad=0,rounding_size=0.9", fc=hc, ec=hc, lw=0.9, zorder=3))
ax.add_patch(plt.Rectangle((xs[0] + 6.0, yO), 6.0, hO, fc=hc, ec="none", zorder=3))
ax.text(xs[0] + 6.0, yO + hO / 2, "Outputs", ha="center", va="center", fontsize=6.0, fontweight="bold", color="white", zorder=5)
outs = ["Monthly 250 m relative wetness, 2019 to 2026", "Winter caution flag (NDVI ≥ 0.30)",
        "Robust dynamics and trend maps", "Code, edges and provenance (Zenodo)"]
ox = [xs[0] + 14.5, xs[0] + 14.5, xs[0] + 56.0, xs[0] + 56.0]
oy = [yO + hO * 0.68, yO + hO * 0.30, yO + hO * 0.68, yO + hO * 0.30]
for t, x, y in zip(outs, ox, oy):
    ax.text(x, y, "•", ha="left", va="center", fontsize=5.3, color=hc, zorder=5)
    ax.text(x + 1.5, y, t, ha="left", va="center", fontsize=5.3, color=INK, zorder=5)

# ---------------------------------------------------------------- connectors
gap_top = yP + hP + 4.2          # leave room for phase labels
for i in (0, 1):                                     # Sentinel-2 -> steps 1, 2
    arrow(xs[i] + W / 2, yI, xs[i] + W / 2, yP + hP)
arrow(xs[2] + W / 2, yI, xs[2] + W / 2, yP + hP)     # terrain -> 3
arrow(xs[3] + W / 2, yI, xs[3] + W / 2, yP + hP)     # independent -> 4
for i in range(4):                                   # step chain
    arrow(xs[i] + W, yP + (hP - 3.9) / 2, xs[i + 1], yP + (hP - 3.9) / 2)
arrow(xs[4] + W / 2, yP, xs[4] + W / 2, yO + hO)     # 5 -> outputs

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"R_Fig02_workflow.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("saved")
