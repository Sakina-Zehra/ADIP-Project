"""
step2e_sam2_refine.py  --  NEW segmenter: SegFormer -> SAM 2 boundary refinement.

SegFormer decides WHAT is a pothole; SAM 2 refines WHERE its edge is.
For every pothole region in a SegFormer mask:
  prompt = padded box + most-confident interior points (from the SegFormer probabilities) + negative points
           just outside the region (lowest probability)
  SAM 2 returns a sharper mask. SAFETY CHECK: the SAM 2 mask is kept only if its IoU with the SegFormer
  region is >= iou_min (otherwise SAM 2 probably grabbed a different object -> keep the SegFormer region).
iou_min and the number of negative points are chosen on VAL.

Run AFTER step2c (needs its *_probs.npz files) and, if you want the fine-tuned decoder, after step2d train.

    python step2e_sam2_refine.py --base segformer_rgbd_s1 --sam facebook/sam2.1-hiera-small --decoder-seed 1
    python step2e_sam2_refine.py --base segformer_rgbd_s1 --sam facebook/sam2.1-hiera-small --zero-shot

Output: outputs/masks/<base>_sam2_<split>.npz   (or <base>_sam2zs_<split>.npz with --zero-shot)
"""
import argparse, os, sys
import numpy as np, pandas as pd
import pothole_common as pc
import dl_common as dc
from step2d_sam2_depth import load_predictor, rgb_of, sam_best


def refine_image(pred, base_mask, prob, iou_min, n_neg, rng):
    out = np.zeros((pc.H, pc.W), np.uint8)
    n_acc = 0
    for c in dc.components(base_mask, 100):
        box, pts, labs = dc.prompts_from_mask(c, prob=prob, pad_frac=0.05, n_pos=2, n_neg=n_neg, rng=rng)
        m, s = sam_best(pred, box, pts, labs)
        iou = pc.dice_iou(m, c)[1]
        if iou >= iou_min and m.sum() <= 0.45 * m.size:
            out |= m; n_acc += 1
        else:
            out |= c
    return dc.clean_mask(out, min_area=300), n_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="SegFormer method tag from step2c, e.g. segformer_rgbd_s1")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-small")
    ap.add_argument("--decoder-seed", type=int, default=1, help="seed of the step2d fine-tuned decoder to load")
    ap.add_argument("--zero-shot", action="store_true", help="use the original SAM 2 decoder")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()
    idx = dc.index()
    dec = None if args.zero_shot else os.path.join(dc.MODEL_DIR, f"sam2_decoder_{args.sam.split('/')[-1]}_s{args.decoder_seed}.pt")
    if dec and not os.path.exists(dec):
        print(f"!! {dec} not found -> using the zero-shot SAM 2 decoder")
        dec = None
    pred = load_predictor(args.sam, dec)
    tag = f"{args.base}_sam2" + ("zs" if dec is None else "")

    def load_base(split):
        mp, pp = dc.mask_path(args.base, split), dc.mask_path(args.base, split).replace(".npz", "_probs.npz")
        if not (os.path.exists(mp) and os.path.exists(pp)):
            sys.exit(f"{mp} / {pp} not found -- run  python step2c_segformer.py predict ...  first")
        return dc.load_masks(mp), dc.load_probs(pp)

    # ---- tune on val
    va = dc.split_ids("val")
    bm, bp = load_base("val")
    gts = dc.gt_masks_for(va, idx)
    grid = [(iou_min, nn) for iou_min in (0.3, 0.5, 0.7, 0.85) for nn in (0, 2)]
    res = {g: [] for g in grid}
    base_d = []
    for n, i in enumerate(va, 1):
        pred.set_image(rgb_of(idx, i))
        base_d.append(pc.dice_iou(bm[i], gts[i])[0])
        for g in grid:
            m, _ = refine_image(pred, bm[i], bp[i], g[0], g[1], np.random.default_rng(0))
            res[g].append(pc.dice_iou(m, gts[i])[0])
        if n % 50 == 0:
            print(f"  {n}/{len(va)}")
    gbest = max(res, key=lambda g: np.mean(res[g]))
    print(f"val Dice: SegFormer alone {np.mean(base_d):.4f}  ->  refined {np.mean(res[gbest]):.4f}  "
          f"(iou_min {gbest[0]}, negatives {gbest[1]})")
    for g in grid:
        print(f"   iou_min {g[0]:.2f} neg {g[1]}: {np.mean(res[g]):.4f}")
    dc.write_json(os.path.join(dc.MODEL_DIR, f"{tag}_config.json"),
                  dict(base=args.base, sam=args.sam, decoder=dec, iou_min=gbest[0], n_neg=gbest[1],
                       val_dice_base=float(np.mean(base_d)), val_dice_refined=float(np.mean(res[gbest]))))
    # ---- predict
    for split in args.splits.split(","):
        ids = dc.split_ids(split)
        bm, bp = (bm, bp) if split == "val" else load_base(split)
        g_split = dc.gt_masks_for(ids, idx)
        masks, log = [], []
        for i in ids:
            pred.set_image(rgb_of(idx, i))
            m, nacc = refine_image(pred, bm[i], bp[i], gbest[0], gbest[1], np.random.default_rng(0))
            masks.append(m)
            log.append(dict(image_id=i, accepted=nacc, dice_base=pc.dice_iou(bm[i], g_split[i])[0],
                            dice=pc.dice_iou(m, g_split[i])[0]))
        dc.save_masks(dc.mask_path(tag, split), ids, masks)
        L = pd.DataFrame(log)
        L.to_csv(dc.mask_path(tag, split).replace(".npz", "_log.csv"), index=False)
        print(f"[ok] {split}: base Dice {L.dice_base.mean():.4f} -> refined {L.dice.mean():.4f}   {dc.mask_path(tag, split)}")


if __name__ == "__main__":
    main()
