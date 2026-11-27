"""
step2d_sam2_depth.py  --  NEW segmenter: DEPTH-PROMPTED SAM 2.

Idea: the depth map finds WHERE the pothole is, SAM 2 (Meta, 2024) draws its exact boundary.
  1. Fit the road plane to the whole depth map (no pothole mask used)        dl_common.fit_road_plane
  2. Regions > thr cm below the plane = depth blobs (likely potholes)          dl_common.depth_blobs
  3. Each blob -> prompt: padded box + deepest point + interior point + 2 negative road points
  4. SAM 2 on the RGB image with that prompt -> one mask per pothole; union = final mask
  5. Images with unreliable depth (or no blob) -> FALLBACK prompt from another segmenter's mask
     (default: your classical step2 masks, outputs/pred_masks_<split>.npz)
Optional fine-tuning: SAM 2's large image encoder stays frozen; only the small prompt encoder + mask decoder
are trained on the TRAIN split (prompts = jittered GT boxes/points and real depth blobs).

Needs a GPU + the official SAM 2 package:
    pip install "git+https://github.com/facebookresearch/sam2.git"

    python step2d_sam2_depth.py train   --sam facebook/sam2.1-hiera-small --seed 1      # fine-tune decoder
    python step2d_sam2_depth.py predict --sam facebook/sam2.1-hiera-small --seed 1      # tune on val, predict val+test
    python step2d_sam2_depth.py predict --sam facebook/sam2.1-hiera-small --zero-shot   # ablation: no fine-tuning

Outputs
    outputs/models/sam2_decoder_<sam>_s<seed>.pt
    outputs/masks/sam2_depth_s<seed>_<split>.npz      (or sam2_depth_zs_<split>.npz for --zero-shot)
    outputs/masks/sam2_depth_s<seed>_<split>_log.csv  per image: prompt source (depth / fallback), n prompts, Dice
"""
import argparse, os, sys, time, json
import numpy as np, cv2, pandas as pd
import pothole_common as pc
import dl_common as dc

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is required. On Colab it is pre-installed.")


# ====================================================================== SAM 2 loading / inference
def load_predictor(sam_id, decoder_path=None, device=None):
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        sys.exit('SAM 2 not installed:  pip install "git+https://github.com/facebookresearch/sam2.git"')
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pred = SAM2ImagePredictor.from_pretrained(sam_id, device=device)
    if decoder_path:
        if not os.path.exists(decoder_path):
            sys.exit(f"{decoder_path} not found -- run  python step2d_sam2_depth.py train  first (or use --zero-shot)")
        sd = torch.load(decoder_path, map_location=device)
        pred.model.sam_mask_decoder.load_state_dict(sd["mask_decoder"])
        pred.model.sam_prompt_encoder.load_state_dict(sd["prompt_encoder"])
        print(f"loaded fine-tuned decoder {decoder_path}")
    pred.model.eval()
    return pred


def rgb_of(idx, iid):
    bgr, _ = pc.load_rgb(idx.at[iid, "rgb_path"])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sam_best(pred, box, pts, labs):
    """Run SAM 2 on the image set in `pred` with one prompt; return (mask uint8, score)."""
    with torch.inference_mode():
        masks, scores, _ = pred.predict(point_coords=pts if len(pts) else None,
                                        point_labels=labs if len(pts) else None,
                                        box=box, multimask_output=True)
    k = int(np.argmax(scores))
    return (masks[k] > 0).astype(np.uint8), float(scores[k])


def segment_image(pred, rel, ok, fallback_mask, cfg, rng):
    """Full depth-prompted inference for one image (pred.set_image already called).
    Returns (mask, source, n_prompts)."""
    prompts = []
    if ok:
        for b in dc.depth_blobs(rel, thr_cm=cfg["thr_cm"], top_k=cfg["top_k"]):
            prompts.append((dc.prompts_from_blob(b, rng=rng, n_neg=cfg["n_neg"]), b["mask"]))
    source = "depth"
    if not prompts and fallback_mask is not None and fallback_mask.any():
        source = "fallback"
        for c in dc.components(fallback_mask, 300)[:cfg["top_k"]]:
            prompts.append((dc.prompts_from_mask(c, n_neg=cfg["n_neg"], rng=rng), c))
    union = np.zeros((pc.H, pc.W), np.uint8)
    for (box, pts, labs), ref in prompts:
        m, s = sam_best(pred, box, pts, labs)
        area_ok = m.sum() <= 0.45 * m.size
        overlap = (m & ref).sum() / max(ref.sum(), 1)
        if s >= cfg["min_score"] and area_ok and overlap >= 0.2:
            union |= m
    if not union.any():
        if fallback_mask is not None and fallback_mask.any():
            union, source = fallback_mask.astype(np.uint8), "fallback_raw"
        else:
            source = "none"
    return dc.clean_mask(union, min_area=300), source, len(prompts)


def load_fallback(name, split):
    if name in (None, "", "none"):
        return {}
    p = os.path.join(pc.OUT, f"pred_masks_{split}.npz") if name == "classical" else dc.mask_path(name, split)
    if not os.path.exists(p):
        print(f"!! fallback masks {p} not found -> images without a depth prompt get an empty mask")
        return {}
    return dc.load_masks(p)


# ====================================================================== fine-tuning
def train_prompts(gt, rel, ok, rng):
    """Prompts for one TRAIN image: (box, pts, labs, target) list. Mix of depth blobs and jittered GT."""
    out = []
    comps = dc.components(gt, 200)
    blobs = dc.depth_blobs(rel) if ok else []
    for c in comps:
        use_blob = None
        if blobs and rng.random() < 0.5:
            ov = [(b["mask"] & c).sum() / max(c.sum(), 1) for b in blobs]
            j = int(np.argmax(ov))
            if ov[j] > 0.2:
                use_blob = blobs[j]
        if use_blob is not None:
            box, pts, labs = dc.prompts_from_blob(use_blob, rng=rng, n_neg=int(rng.integers(0, 3)))
        else:
            box, pts, labs = dc.prompts_from_mask(c, n_pos=int(rng.integers(1, 3)), n_neg=int(rng.integers(0, 3)), rng=rng)
            w, h = box[2] - box[0], box[3] - box[1]
            box = box + rng.uniform(-0.15, 0.15, 4).astype(np.float32) * np.array([w, h, w, h], np.float32)
            box = np.clip(box, 0, [pc.W - 1, pc.H - 1, pc.W - 1, pc.H - 1]).astype(np.float32)
            if rng.random() < 0.2:                      # sometimes box only / points only
                pts, labs = pts[:0], labs[:0]
            elif rng.random() < 0.1:
                box = None
        # target = all GT pixels belonging to components that the prompt box mostly covers
        tgt = np.zeros_like(gt)
        bx = box if box is not None else dc.prompts_from_mask(c, n_neg=0)[0]
        for c2 in comps:
            ys, xs = np.nonzero(c2)
            inside = ((xs >= bx[0]) & (xs <= bx[2]) & (ys >= bx[1]) & (ys <= bx[3])).mean()
            if inside > 0.5:
                tgt |= c2
        if not tgt.any():
            tgt = c
        out.append((box, pts, labs, tgt))
    return out


def decoder_forward(pred, box, pts, labs):
    """Differentiable SAM 2 decoder pass for the image currently set in `pred`
    (replicates SAM2ImagePredictor._predict without torch.no_grad). Returns (mask logits (3,H,W), iou pred (3,))."""
    have_pts = pts is not None and len(pts) > 0
    mask_input, coords, labels, ubox = pred._prep_prompts(pts if have_pts else None, labs if have_pts else None,
                                                          box, None, True)
    concat = (coords, labels) if have_pts else None
    if ubox is not None:
        bc = ubox.reshape(-1, 2, 2)
        bl = torch.tensor([[2, 3]], dtype=torch.int, device=bc.device).repeat(bc.size(0), 1)
        concat = (torch.cat([bc, concat[0]], 1), torch.cat([bl, concat[1]], 1)) if concat is not None else (bc, bl)
    sparse, dense = pred.model.sam_prompt_encoder(points=concat, boxes=None, masks=None)
    hr = [f[-1].unsqueeze(0) for f in pred._features["high_res_feats"]]
    low, iou, _, _ = pred.model.sam_mask_decoder(
        image_embeddings=pred._features["image_embed"][-1].unsqueeze(0),
        image_pe=pred.model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=True, repeat_image=False, high_res_features=hr)
    logits = pred._transforms.postprocess_masks(low, pred._orig_hw[-1])
    return logits[0], iou[0]


def seg_loss(logits, tgt):
    """logits (3,H,W), tgt (H,W) float -> per-mask loss (3,) and per-mask IoU (3,)"""
    p = torch.sigmoid(logits)
    t = tgt[None].expand_as(p)
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean((1, 2))
    inter = (p * t).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    hard = (p > 0.5).float()
    iou = (hard * t).sum((1, 2)) / ((hard + t).clamp(max=1).sum((1, 2)) + 1e-6)
    return bce + dice, iou


def cmd_train(args):
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    idx = dc.index()
    pred = load_predictor(args.sam)
    dev = next(pred.model.parameters()).device
    params = list(pred.model.sam_mask_decoder.parameters()) + list(pred.model.sam_prompt_encoder.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    tr, va = dc.split_ids("train"), dc.split_ids("val")
    va_sub = list(np.random.default_rng(0).choice(va, size=min(args.val_n, len(va)), replace=False))
    gts_va = dc.gt_masks_for(va_sub, idx)
    fb_va = load_fallback(args.fallback, "val")
    cfg = dict(thr_cm=0.8, top_k=2, n_neg=2, min_score=0.0)
    wpath = os.path.join(dc.MODEL_DIR, f"sam2_decoder_{args.sam.split('/')[-1]}_s{args.seed}.pt")
    os.makedirs(dc.MODEL_DIR, exist_ok=True)

    def validate():
        pred.model.eval(); ds = []
        for i in va_sub:
            pred.set_image(rgb_of(idx, i))
            rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
            m, _, _ = segment_image(pred, rel, ok, fb_va.get(i), cfg, np.random.default_rng(0))
            ds.append(pc.dice_iou(m, gts_va[i])[0])
        return float(np.mean(ds))

    best = validate()
    print(f"zero-shot val Dice (subset of {len(va_sub)}): {best:.4f}")
    torch.save(dict(mask_decoder=pred.model.sam_mask_decoder.state_dict(),
                    prompt_encoder=pred.model.sam_prompt_encoder.state_dict()), wpath)
    for ep in range(1, args.epochs + 1):
        pred.model.sam_mask_decoder.train(); pred.model.sam_prompt_encoder.train()
        t0, run, n = time.time(), 0.0, 0
        for k, i in enumerate(rng.permutation(tr)):
            rgb = rgb_of(idx, i)
            gt = pc.gt_mask(idx.at[i, "label_path"])[0]
            rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
            if rng.random() < 0.5:                       # horizontal flip augmentation
                rgb, gt, rel = rgb[:, ::-1].copy(), gt[:, ::-1].copy(), rel[:, ::-1].copy()
            prompts = train_prompts(gt, rel, ok, rng)
            if not prompts:
                continue
            pred.set_image(rgb)                          # frozen encoder (runs under no_grad inside SAM 2)
            loss = 0.0
            for box, pts, labs, tgt in prompts:
                logits, iou_pred = decoder_forward(pred, box, pts, labs)
                l, iou = seg_loss(logits, torch.from_numpy(tgt.astype(np.float32)).to(dev))
                j = int(torch.argmin(l))                  # SAM-style: only the best of the 3 masks is trained
                loss = loss + l[j] + 0.05 * F.mse_loss(iou_pred, iou.detach())
            loss = loss / len(prompts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run += float(loss); n += 1
        dv = validate()
        flag = ""
        if dv > best:
            best, flag = dv, "  <- best, saved"
            torch.save(dict(mask_decoder=pred.model.sam_mask_decoder.state_dict(),
                            prompt_encoder=pred.model.sam_prompt_encoder.state_dict()), wpath)
        print(f"epoch {ep}  loss {run / max(n, 1):.4f}  val Dice {dv:.4f}  ({time.time() - t0:.0f}s){flag}")
    print(f"[ok] best val Dice {best:.4f} -> {wpath}")


# ====================================================================== predict (tune on val, then val + test)
def cmd_predict(args):
    idx = dc.index()
    dec = None if args.zero_shot else os.path.join(dc.MODEL_DIR, f"sam2_decoder_{args.sam.split('/')[-1]}_s{args.seed}.pt")
    pred = load_predictor(args.sam, dec)
    tag = "sam2_depth_zs" if args.zero_shot else f"sam2_depth_s{args.seed}"
    # ---- tune prompt settings on VAL
    va = dc.split_ids("val")
    gts_va = dc.gt_masks_for(va, idx)
    fb_va = load_fallback(args.fallback, "val")
    grid = [dict(thr_cm=t, top_k=k, n_neg=nn, min_score=ms) for t in (0.6, 0.8, 1.2) for k in (1, 2, 3)
            for nn in (0, 2) for ms in (0.0, 0.5)]
    dices = {j: [] for j in range(len(grid))}
    print(f"tuning {len(grid)} prompt settings on {len(va)} val images ...")
    for n, i in enumerate(va, 1):
        pred.set_image(rgb_of(idx, i))                  # expensive part: once per image
        rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
        for j, cfg in enumerate(grid):
            m, _, _ = segment_image(pred, rel, ok, fb_va.get(i), cfg, np.random.default_rng(0))
            dices[j].append(pc.dice_iou(m, gts_va[i])[0])
        if n % 50 == 0:
            print(f"  {n}/{len(va)}")
    jbest = max(dices, key=lambda j: np.mean(dices[j]))
    cfg = grid[jbest]
    print(f"chosen on val: {cfg}  -> val Dice {np.mean(dices[jbest]):.4f}")
    dc.write_json(os.path.join(dc.MODEL_DIR, f"{tag}_config.json"),
                  dict(cfg, sam=args.sam, decoder=dec, fallback=args.fallback, val_dice=float(np.mean(dices[jbest]))))
    # ---- predict
    for split in args.splits.split(","):
        ids = dc.split_ids(split)
        fb = fb_va if split == "val" else load_fallback(args.fallback, split)
        gts = dc.gt_masks_for(ids, idx)
        masks, log = [], []
        for i in ids:
            pred.set_image(rgb_of(idx, i))
            rel, _, ok = dc.rel_depth_cached(i, idx.at[i, "depth_path"])
            m, src, npr = segment_image(pred, rel, ok, fb.get(i), cfg, np.random.default_rng(0))
            masks.append(m)
            log.append(dict(image_id=i, source=src, n_prompts=npr, depth_ok=ok, dice=pc.dice_iou(m, gts[i])[0]))
        dc.save_masks(dc.mask_path(tag, split), ids, masks)
        L = pd.DataFrame(log)
        L.to_csv(dc.mask_path(tag, split).replace(".npz", "_log.csv"), index=False)
        print(f"[ok] {split}: Dice {L.dice.mean():.4f} -> {dc.mask_path(tag, split)}")
        print("     Dice by prompt source:", L.groupby("source").dice.agg(["count", "mean"]).round(3).to_dict("index"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-small",
                    help="facebook/sam2.1-hiera-tiny | -small | -base-plus | -large")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--val-n", type=int, default=80, help="val images used for per-epoch checking during training")
    ap.add_argument("--fallback", default="classical",
                    help="masks used when depth gives no prompt: 'classical' (step2), a method name in outputs/masks "
                         "(e.g. segformer_rgb_s1), or 'none'")
    ap.add_argument("--zero-shot", action="store_true", help="predict with the original SAM 2 decoder (ablation)")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()
    (cmd_train if args.cmd == "train" else cmd_predict)(args)


if __name__ == "__main__":
    main()
