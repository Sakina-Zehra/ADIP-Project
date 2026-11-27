"""
step3b_features_any.py  --  run YOUR Step 3 feature extraction (step3_features.compute_features, unchanged)
on the masks of ANY segmenter, so every method is measured with exactly the same features.

    python step3b_features_any.py --method classical          --split val     # your step2 masks
    python step3b_features_any.py --method segformer_rgbd_s1  --split test
    python step3b_features_any.py --method all                --split val     # every mask file found
    add --workers 4 to use several CPU cores

Reads   outputs/pred_masks_<split>.npz            (method 'classical')
        outputs/masks/<method>_<split>.npz        (all new methods; also YOLO if you save it there)
Writes  outputs/features/features_<method>_<split>.csv
        outputs/features/fidelity_<method>_<split>.csv   (predicted-mask features vs ground-truth-mask features)

Ground-truth features come from your existing script:
        python step3_features.py --split all --gt-only     (train / val / test GT features)
"""
import argparse, glob, os, sys, re
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import pothole_common as pc
import dl_common as dc
import step3_features as s3

FEAT_DIR = os.path.join(pc.OUT, "features")


def mask_file(method, split):
    if method == "classical":
        return os.path.join(pc.OUT, f"pred_masks_{split}.npz")
    return dc.mask_path(method, split)


def find_methods(split):
    found = []
    if os.path.exists(mask_file("classical", split)):
        found.append("classical")
    for f in sorted(glob.glob(os.path.join(dc.MASK_DIR, f"*_{split}.npz"))):
        name = os.path.basename(f)[: -len(f"_{split}.npz")]
        if not name.endswith("_probs"):
            found.append(name)
    return found


def run(method, split, workers):
    f = mask_file(method, split)
    if not os.path.exists(f):
        sys.exit(f"{f} not found")
    gt_path = os.path.join(pc.OUT, f"features_gt_{split}.csv")
    if not os.path.exists(gt_path):
        sys.exit(f"{gt_path} not found. Run  python step3_features.py --split all --gt-only  first")
    paths = pc.load_index().set_index("image_id")
    z = np.load(f)
    jobs = [(str(i), paths.at[str(i), "rgb_path"], paths.at[str(i), "depth_path"], pk, "pred")
            for i, pk in zip(z["ids"], z["packed"])]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(s3.job, jobs, chunksize=4))
    else:
        res = [s3.job(j) for j in jobs]
    errs = [r for _, r in res if "error" in r]
    if errs:
        print(f"!! {len(errs)} images failed, e.g. {errs[:2]}")
    P = s3.add_water_cue(pd.DataFrame([r for _, r in res if "error" not in r]))
    os.makedirs(FEAT_DIR, exist_ok=True)
    P.round(4).to_csv(os.path.join(FEAT_DIR, f"features_{method}_{split}.csv"), index=False)
    G = pd.read_csv(gt_path)
    G = G[G.image_id.isin(P.image_id)]
    M = G.merge(P, on="image_id", suffixes=("_g", "_p"))
    Gm = M[["image_id"] + [c + "_g" for c in G.columns if c != "image_id" and c + "_g" in M]].rename(columns=lambda c: c[:-2] if c.endswith("_g") else c)
    Pm = M[["image_id"] + [c + "_p" for c in P.columns if c != "image_id" and c + "_p" in M]].rename(columns=lambda c: c[:-2] if c.endswith("_p") else c)
    T = s3.fidelity(Gm, Pm)
    T.to_csv(os.path.join(FEAT_DIR, f"fidelity_{method}_{split}.csv"), index=False)
    key = T[T.feature.isin(["area_cm2", "length_cm", "depth_max", "depth_p90", "rough_lap_in", "stone_dens_in"])]
    print(f"[ok] {method} / {split}: {len(P)} images. Feature agreement with GT masks (Spearman): "
          + ", ".join(f"{r.feature} {r.spearman:.2f}" for r in key.itertuples()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="'classical', a method tag in outputs/masks, or 'all'")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    methods = find_methods(args.split) if args.method == "all" else [args.method]
    print(f"methods: {methods}")
    for m in methods:
        run(m, args.split, args.workers)


if __name__ == "__main__":
    main()
