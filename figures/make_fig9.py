"""Fig. 9 (revision 1): independent checks of the winter excess. Reads revision/mech outputs."""
import json
from pathlib import Path
import importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 7.5, "axes.titleweight": "bold"})
import sys
# usage: python make_fig9.py MECH_DIR GEE_EXPORT_DIR OUT_DIR   (MECH_DIR = --out of scripts/10_mechanism_checks.py)
M, GEE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.loads((M / "mechanism_results.json").read_text())
A = np.load(M / "mechanism_arrays.npz")
spec = importlib.util.spec_from_file_location("dyn", str(Path(__file__).resolve().parents[1] / "scripts" / "03_analyze_wetness_dynamics.py"))
DYN = importlib.util.module_from_spec(spec); spec.loader.exec_module(DYN)

low, Nm, ex_w, ex_a, vv_w, vv_a = A["low"], A["Nm"], A["ex_w"], A["ex_a"], A["vv_w"], A["vv_a"]
CL = [(-1, 0.10, "< 0.10"), (0.10, 0.15, "0.10–\n0.15"), (0.15, 0.30, "0.15–\n0.30"), (0.30, 0.50, "0.30–\n0.50"), (0.50, 2, "> 0.50")]
ratio_o, ratio_v = [], []
for lo, hi, _ in CL:
    m = low & (Nm >= lo) & (Nm < hi)
    ratio_o.append(np.nanmedian(ex_w[m]) / np.nanmedian(ex_a[m]))
    ratio_v.append(np.nanmedian(vv_w[m]) / np.nanmedian(vv_a[m]))
# SMAP and ERA5 regional ratios (low-slope)
S, sm, _ = DYN.read_stack(str(GEE / "jazan_smap_sm_surface_monthly_*.tif"))
pix, H, Wd = A["pix"], int(A["H"]), int(A["Wd"])
mon = np.array([m for _, m in sm]); Sx = S.reshape(S.shape[0], -1)[:, pix][:, low]
sc = np.array([np.nanmean(Sx[mon == m]) for m in range(1, 13)])
smap_ratio = (np.mean(sc[[11, 0]]) - np.mean(sc[[4, 5]])) / (sc[7] - np.mean(sc[[4, 5]]))
e5 = np.array(R["era5_swvl1_cycle_low_slope"]); era_ratio = (np.mean(e5[[11, 0]]) - np.mean(e5[[4, 5]])) / (e5[7] - np.mean(e5[[4, 5]]))

fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.6), gridspec_kw=dict(hspace=0.62, wspace=0.42))
# a ratio winter change / August change
a = axs[0, 0]; x = np.arange(len(CL)); w = 0.38
a.bar(x - w / 2, ratio_o, w, color="#d95f02", label="OPTRAM (W)")
a.bar(x + w / 2, ratio_v, w, color="#1f78b4", label="Sentinel-1 VV (dB)")
a.axhline(smap_ratio, color="#33a02c", lw=1.1, ls="--", label=f"SMAP L4 ({smap_ratio:.2f})")
a.axhline(era_ratio, color="#6a3d9a", lw=1.1, ls=":", label=f"ERA5-Land ({era_ratio:.2f})")
a.axhline(1, color="#888", lw=0.6); a.axhline(0, color="#444", lw=0.6)
a.set_xticks(x); a.set_xticklabels([c[2] for c in CL], fontsize=6.3); a.set_xlabel("Record-mean NDVI class (low-slope terrain)")
a.set_ylabel("(Dec–Jan − May–Jun) / (Aug − May–Jun)")
a.set_title("a  Winter change relative to August change", loc="left"); a.legend(frameon=False, fontsize=6, loc="upper left")
# b monthly cycle relative to May-Jun, vegetated class
b = axs[0, 1]; mm = np.arange(1, 13)
oc = np.array(R["optram_cycle_low_slope_by_ndvi"]["0.30 to 0.50"]); vc = np.array(R["s1_vv_cycle_low_slope_by_ndvi"]["0.30 to 0.50"])
b.plot(mm, oc - oc[[4, 5]].mean(), "-o", ms=3, color="#d95f02", label="OPTRAM W")
b.set_ylabel("OPTRAM W minus May–Jun", color="#d95f02"); b.axhline(0, color="#999", lw=0.5)
b2 = b.twinx(); b2.spines["right"].set_visible(True)
b2.plot(mm, vc - vc[[4, 5]].mean(), "-s", ms=3, color="#1f78b4", label="VV")
b2.set_ylabel("VV minus May–Jun (dB)", color="#1f78b4")
b.set_xticks(mm); b.set_xticklabels(list("JFMAMJJASOND")); b.set_xlabel("Month")
b.set_title("b  Seasonal cycle, NDVI 0.30–0.50", loc="left")
b.set_ylim(-0.05, 0.30); b2.set_ylim(-0.05 / 0.30 * 1.2, 1.2)
# c per-scene relative B12 decline per 10 deg solar zenith
c = axs[1, 0]
f = pd.read_csv(M / "scene_sza_regression_by_stratum.csv")
order = ["bare_flat", "cropland", "north_slope", "sparse_flat", "south_slope", "veg_flat"]
names = {"bare_flat": "Bare, flat", "cropland": "Cropland", "north_slope": "North slope", "sparse_flat": "Sparse, flat",
         "south_slope": "South slope", "veg_flat": "Vegetated, flat"}
f = f.set_index("stratum").loc[order]
rel = json.loads((M / "scene_dj_vs_mj_all.json").read_text())
vals = [100 * rel[s]["b12_rel_med"] for s in order]
lo = [100 * (rel[s]["b12_rel_med"] - rel[s]["b12_rel_q25"]) for s in order]; hi = [100 * (rel[s]["b12_rel_q75"] - rel[s]["b12_rel_med"]) for s in order]
c.barh(np.arange(6), vals, xerr=[lo, hi], color=["#bdbdbd", "#a6d854", "#8da0cb", "#e5c494", "#fc8d62", "#66c2a5"], ecolor="#555", capsize=2)
c.set_yticks(np.arange(6)); c.set_yticklabels([f"{names[s]} (NDVI {rel[s]['ndvi_mean']:.2f})" for s in order], fontsize=6.3)
c.axvline(0, color="#444", lw=0.6); c.set_xlabel("B12, Dec–Jan relative to May–Jun (%, median and IQR of points)")
c.set_title("c  B12 at 720 fixed points, 2023–2025", loc="left")
# d STR / NDVI split
d = axs[1, 1]; sp = R["str_ndvi_split_low_slope"]; keys = list(sp.keys())
fs = [sp[k]["from_str"] for k in keys]; fn = [sp[k]["from_ndvi"] for k in keys]; tot = [sp[k]["w_change"] for k in keys]
xx = np.arange(len(keys))
d.bar(xx, fs, 0.6, color="#e6550d", label="From STR (SWIR)"); d.bar(xx, fn, 0.6, color="#74c476", label="From NDVI")
d.plot(xx, tot, "kD", ms=3.5, label="Net change in W"); d.axhline(0, color="#444", lw=0.6)
d.set_xticks(xx); d.set_xticklabels([c[2] for c in CL], fontsize=6.3); d.set_xlabel("Record-mean NDVI class (low-slope terrain)")
d.set_ylabel("Dec–Jan minus May–Jun, W"); d.legend(frameon=False, fontsize=6, loc="upper left")
d.set_title("d  Winter change in W: STR and NDVI parts", loc="left")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"R_Fig09_independent_checks.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("ratios OPTRAM", np.round(ratio_o, 2), "VV", np.round(ratio_v, 2), "SMAP", round(smap_ratio, 3), "ERA5", round(era_ratio, 3))
json.dump(dict(optram=[round(float(v), 2) for v in ratio_o], vv=[round(float(v), 2) for v in ratio_v], smap=round(float(smap_ratio), 3),
               era5=round(float(era_ratio), 3), classes=[c[2].replace(chr(10), "") for c in CL]), open(M / "winter_aug_ratios.json", "w"), indent=1)
