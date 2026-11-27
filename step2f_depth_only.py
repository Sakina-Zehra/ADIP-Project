"""
step2f_depth_only.py  --  ABLATION baseline: depth blobs alone as the segmentation (no learning, no SAM 2).

Same prompts as step2d, but the depth blob itself is the mask. Comparing this with step2d shows how much
SAM 2 adds on top of the depth cue. Runs on CPU in about a minute.

    python step2f_depth_only.py                 # val + test
Output: outputs/masks/depth_only_<split>.npz
"""
import argparse
import numpy as np
import pothole_common as pc
import dl_common as dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--fallback", default="classical", help="'classical' (step2 masks), a method tag, or 'none'")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()
    idx = dc.index()
    for split in args.splits.split(","):
        ids = dc.split_ids(split)
        fb = {}
        if args.fallback == "classical":
            import os
            f = os.path.join(pc.OUT, f"pred_masks_{split}.npz")
            fb = dc.load_masks(f) if os.path.exists(f) else {}
        elif args.fallback != "none":
            fb = dc.load_masks(dc.mask_path(args.fallback, split))
        gts = dc.gt_masks_for(ids, idx)
        masks, n_fb = [], 0
        for i in ids:
            rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
            u = np.zeros((pc.H, pc.W), np.uint8)
            for b in (dc.depth_blobs(rel, thr_cm=args.thr, top_k=args.top_k) if ok else []):
                u |= b["mask"]
            if not u.any() and i in fb:
                u, n_fb = fb[i].astype(np.uint8), n_fb + 1
            masks.append(dc.clean_mask(u, 300))
        dc.save_masks(dc.mask_path("depth_only", split), ids, masks)
        print(f"[ok] {split}: Dice {dc.mean_dice(dict(zip(ids, masks)), gts):.4f}  ({n_fb} images used the fallback)")


if __name__ == "__main__":
    main()
