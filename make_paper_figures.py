"""
make_paper_figures.py  --  builds the paper figures from saved results (CPU only, ~1 minute).

    python make_paper_figures.py

Writes
    figures/Figure_2.png   qualitative segmentation examples on TEST images (300 dpi)
                           rows: best / good / typical / failure case (picked by SegFormer RGB-D Dice)
                           columns: RGB | relative depth | ground truth | classical | SAM 2 (fine-tuned) | SegFormer RGB-D
    figures/Figure_3.pdf   severity feature importance (from outputs/severity_ml/importance_test.csv)
Upload the figures/ folder to Overleaf next to main.tex.
"""
import os
import numpy as np, cv2, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pothole_common as pc
import dl_common as dc

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
SPLIT = "test"

# ----------------------------------------------------------------- Figure 2
COLS = [("classical", "Classical"), ("sam2_depth_s1", "SAM 2 (fine-tuned)"), ("segformer_rgbd_s1", "SegFormer RGB-D")]
idx = dc.index()
ids = dc.split_ids(SPLIT)
gts = dc.gt_masks_for(ids, idx)
masks = {}
for key, _ in COLS:
    f = os.path.join(pc.OUT, f"pred_masks_{SPLIT}.npz") if key == "classical" else dc.mask_path(key, SPLIT)
    if os.path.exists(f):
        masks[key] = dc.load_masks(f)
    else:
        print(f"!! {f} not found -> column '{key}' left empty")
cols = [(k, t) for k, t in COLS if k in masks]
ref = "segformer_rgbd_s1" if "segformer_rgbd_s1" in masks else cols[-1][0]
common = [i for i in ids if all(i in masks[k] for k, _ in cols)]
d = pd.Series({i: pc.dice_iou(masks[ref][i], gts[i])[0] for i in common}).sort_values()
pick = [d.index[-1], d.index[int(0.75 * len(d))], d.index[len(d) // 2], d.index[0]]
row_names = ["Best", "Good", "Typical", "Failure"]


def overlay(rgb, m, colour):
    out = rgb.copy()
    tint = np.zeros_like(rgb); tint[:] = colour
    a = (m > 0)[..., None]
    out = np.where(a, (0.55 * out + 0.45 * tint).astype(np.uint8), out)
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, colour, 2)
    return out


n_c = 3 + len(cols)
fig, axes = plt.subplots(len(pick), n_c, figsize=(2.2 * n_c, 1.75 * len(pick)))
for r, (i, rn) in enumerate(zip(pick, row_names)):
    bgr, _ = pc.load_rgb(idx.at[i, "rgb_path"])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
    panels = [(rgb, "RGB"), (None, "Relative depth"), (overlay(rgb, gts[i], (0, 255, 0)), "Ground truth")]
    for k, t in cols:
        dd = pc.dice_iou(masks[k][i], gts[i])[0]
        panels.append((overlay(rgb, masks[k][i], (255, 60, 60)), f"{t}\nDice {dd:.2f}"))
    for c, (img, title) in enumerate(panels):
        ax = axes[r, c]
        if title == "Relative depth":
            ax.imshow(np.clip(np.nan_to_num(rel, nan=0.0), -2, 10), cmap="magma", vmin=-2, vmax=10)
            if not ok:
                ax.text(5, 30, "unreliable", color="w", fontsize=6)
        else:
            ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0 or c >= 3:
            ax.set_title(title if r == 0 or c < 3 else title.split("\n")[-1], fontsize=7)
        if c == 0:
            ax.set_ylabel(rn, fontsize=8)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "Figure_2.png"), dpi=300)
plt.close(fig)
print(f"[ok] {OUT}/Figure_2.png  (images {pick})")

# ----------------------------------------------------------------- Figure 3
f = os.path.join(pc.OUT, "severity_ml", f"importance_{SPLIT}.csv")
if os.path.exists(f):
    imp = pd.read_csv(f, index_col=0).iloc[:, 0].sort_values(ascending=False).head(15)[::-1]
    nice = {"depth_p50": "Median depth", "depth_p90": "90th-pct depth", "depth_max": "Max depth",
            "depth_rough": "Depth roughness", "depth_range": "Depth range", "depth_valid_frac": "Valid-depth fraction",
            "depth_ok": "Depth reliable", "smooth_ratio": "Smoothness ratio", "chroma_std_in": "Colour variation",
            "area_frac": "Area fraction", "area_px": "Area (px)", "area_cm2": "Area (cm$^2$)", "length_cm": "Length (cm)",
            "width_cm": "Width (cm)", "diam_cm": "Diameter (cm)", "diam_px_norm": "Diameter (norm.)",
            "rough_lap_in": "Texture roughness", "rough_lap_ratio": "Texture ratio", "stone_dens_in": "Stone density",
            "water_cue": "Water cue", "dark_in": "Darkness", "pale_cue": "Pale cue", "z_cm": "Camera height"}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh([nice.get(k, k) for k in imp.index], imp.values, color="#3B6EA8")
    ax.set_xlabel("Mean |SHAP| (CatBoost, ground-truth outlines)" if "shap" in imp.name else imp.name.replace("_", " "))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "Figure_3.pdf"))
    plt.close(fig)
    print(f"[ok] {OUT}/Figure_3.pdf")
else:
    print(f"!! {f} not found -> run  python step4b_severity_ml.py --test  first")
