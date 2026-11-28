"""
step2c_segformer.py  --  NEW segmenter: SegFormer (Xie et al., NeurIPS 2021) on RGB or RGB + relative depth.

RGB-D input = 4 channels: R, G, B + relative depth (depth minus a road plane fitted to the WHOLE image,
see dl_common.fit_road_plane -- no pothole mask is used, so nothing leaks from the ground truth).
The pretrained first layer is widened from 3 to 4 input channels: RGB weights copied, depth weights = their mean.

Run on a GPU (Google Colab T4 is enough).

    # train (uses train split, early-stops on val Dice), then predict val + test
    python step2c_segformer.py train   --input rgbd --seed 1
    python step2c_segformer.py predict --input rgbd --seed 1           # writes val + test masks

    # RGB-only ablation (same commands with --input rgb)
    python step2c_segformer.py train   --input rgb --seed 1
    python step2c_segformer.py predict --input rgb --seed 1

Outputs
    outputs/models/segformer_<input>_s<seed>.pt                 best weights (by val Dice)
    outputs/masks/segformer_<input>_s<seed>_<split>.npz         masks, same format as step2 (for step3b)
    outputs/masks/segformer_<input>_s<seed>_<split>_probs.npz   probabilities (used by step2e refinement)
    outputs/models/segformer_<input>_s<seed>_config.json        chosen threshold, val Dice, settings
"""
import argparse, os, sys, time, json, math
import numpy as np, cv2
import pothole_common as pc
import dl_common as dc

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    sys.exit("PyTorch is required for this script. On Colab it is pre-installed; locally: pip install torch")

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ====================================================================== data
class PotholeSet(Dataset):
    def __init__(self, ids, idx, use_depth, augment):
        self.ids, self.idx, self.use_depth, self.augment = ids, idx, use_depth, augment

    def __len__(self):
        return len(self.ids)

    def load(self, iid):
        bgr, _ = pc.load_rgb(self.idx.at[iid, "rgb_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        m = pc.gt_mask(self.idx.at[iid, "label_path"])[0].astype(np.float32)
        if self.use_depth:
            rel, _, _ = dc.rel_depth_cached(iid, self.idx.at[iid, "depth_path"])
            dch = dc.rel_to_channel(rel)
        else:
            dch = None
        return rgb, dch, m

    def aug(self, rgb, dch, m, k):
        # fresh generator per item: torch gives every worker / epoch a different initial seed
        r = np.random.default_rng((torch.initial_seed() + 7919 * k) % (2 ** 32))
        if r.random() < 0.5:
            rgb, m = rgb[:, ::-1], m[:, ::-1]
            dch = dch[:, ::-1] if dch is not None else None
        if r.random() < 0.5:
            rgb, m = rgb[::-1], m[::-1]
            dch = dch[::-1] if dch is not None else None
        # random scale + rotation (same transform for every channel)
        if r.random() < 0.7:
            s = r.uniform(0.8, 1.25)
            a = r.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((pc.W / 2, pc.H / 2), a, s)
            M[:, 2] += r.uniform(-0.08, 0.08, 2) * [pc.W, pc.H]
            rgb = cv2.warpAffine(np.ascontiguousarray(rgb), M, (pc.W, pc.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            m = cv2.warpAffine(np.ascontiguousarray(m), M, (pc.W, pc.H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            if dch is not None:
                dch = cv2.warpAffine(np.ascontiguousarray(dch), M, (pc.W, pc.H), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=dc.REL_ROAD)
        # colour jitter on RGB only
        if r.random() < 0.8:
            rgb = rgb * r.uniform(0.75, 1.25) + r.uniform(-0.08, 0.08)
            g = rgb.mean(axis=2, keepdims=True)
            rgb = g + (rgb - g) * r.uniform(0.7, 1.3)
            rgb = np.clip(rgb, 0, 1)
        if dch is not None and r.random() < 0.3:          # depth sensor noise
            dch = np.clip(dch + r.normal(0, 0.01, dch.shape).astype(np.float32), 0, 1)
        return np.ascontiguousarray(rgb), (np.ascontiguousarray(dch) if dch is not None else None), np.ascontiguousarray(m)

    def __getitem__(self, k):
        iid = self.ids[k]
        rgb, dch, m = self.load(iid)
        if self.augment:
            rgb, dch, m = self.aug(rgb, dch, m, k)
        x = (rgb - MEAN) / STD
        if dch is not None:
            x = np.concatenate([x, ((dch - 0.5) / 0.25)[..., None]], axis=2)
        x = torch.from_numpy(x.transpose(2, 0, 1).copy()).float()
        y = torch.from_numpy((m > 0.5).astype(np.float32))[None]
        return x, y, iid


# ====================================================================== model
def build_model(backbone, in_ch):
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError:
        sys.exit("pip install transformers")
    model = SegformerForSemanticSegmentation.from_pretrained(backbone, num_labels=1, ignore_mismatched_sizes=True)
    if in_ch != 3:
        # find the first 3-channel convolution (the first patch embedding). Its location inside the model
        # differs between transformers versions, so search for it instead of using a fixed path.
        name, pe = next(((n, m) for n, m in model.named_modules()
                         if isinstance(m, nn.Conv2d) and m.in_channels == 3), (None, None))
        if pe is None:
            sys.exit("could not find the first 3-channel convolution in the SegFormer model")
        new = nn.Conv2d(in_ch, pe.out_channels, kernel_size=pe.kernel_size, stride=pe.stride, padding=pe.padding,
                        bias=pe.bias is not None)
        with torch.no_grad():
            new.weight[:, :3] = pe.weight
            new.weight[:, 3:] = pe.weight.mean(dim=1, keepdim=True)
            if pe.bias is not None:
                new.bias.copy_(pe.bias)
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], new)
        print(f"first layer {name}: 3 -> {in_ch} input channels")
        model.config.num_channels = in_ch
        for m in model.modules():                    # some versions also store num_channels on sub-modules
            if hasattr(m, "num_channels") and getattr(m, "num_channels") == 3:
                try:
                    m.num_channels = in_ch
                except Exception:
                    pass
    return model


def forward(model, x):
    logits = model(pixel_values=x).logits                      # B,1,H/4,W/4
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_probs(model, loader, device, tta=True):
    model.eval()
    out = {}
    for x, _, iids in loader:
        x = x.to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            p = torch.sigmoid(forward(model, x))
            if tta:
                p = p + torch.sigmoid(forward(model, x.flip(-1))).flip(-1)
                p = p + torch.sigmoid(forward(model, x.flip(-2))).flip(-2)
                p = p / 3
        for i, pi in zip(iids, p[:, 0].float().cpu().numpy()):
            out[i] = pi
    return out


def probs_to_masks(probs, thr, min_area=300):
    return {i: dc.clean_mask(p > thr, min_area=min_area) for i, p in probs.items()}


def dice_at(probs, gts, thr):
    return dc.mean_dice(probs_to_masks(probs, thr), gts)


# ====================================================================== commands
def names(args):
    tag = f"segformer_{args.input}_s{args.seed}"
    return tag, os.path.join(dc.MODEL_DIR, f"{tag}.pt"), os.path.join(dc.MODEL_DIR, f"{tag}_config.json")


def cmd_train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("!! no GPU found -- training will be very slow. On Colab: Runtime > Change runtime type > T4 GPU")
    idx = dc.index()
    tr, va = dc.split_ids("train"), dc.split_ids("val")
    use_depth = args.input == "rgbd"
    if use_depth:
        print("caching relative depth (first run only) ...")
        for i in tr + va:
            dc.rel_depth_cached(i, idx.at[i, "depth_path"])
    dl_tr = DataLoader(PotholeSet(tr, idx, use_depth, True), batch_size=args.bs, shuffle=True, num_workers=args.workers,
                       drop_last=True, persistent_workers=args.workers > 0)
    dl_va = DataLoader(PotholeSet(va, idx, use_depth, False), batch_size=args.bs, shuffle=False, num_workers=args.workers)
    gts_va = dc.gt_masks_for(va, idx)
    model = build_model(args.backbone, 4 if use_depth else 3).to(device)
    opt = torch.optim.AdamW([
        {"params": model.segformer.parameters(), "lr": args.lr},
        {"params": model.decode_head.parameters(), "lr": args.lr * 10},
    ], weight_decay=0.01)
    total = args.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (1 - s / total) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    tag, wpath, cpath = names(args)
    os.makedirs(dc.MODEL_DIR, exist_ok=True)
    best, bad = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                loss = loss_fn(forward(model, x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        probs = predict_probs(model, dl_va, device, tta=False)
        dv = dice_at(probs, gts_va, 0.5)
        flag = ""
        if dv > best:
            best, bad, flag = dv, 0, "  <- best, saved"
            torch.save(model.state_dict(), wpath)
        else:
            bad += 1
        print(f"epoch {ep:3d}  loss {run / len(dl_tr):.4f}  val Dice {dv:.4f}  ({time.time() - t0:.0f}s){flag}")
        if bad >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
    dc.write_json(cpath, dict(tag=tag, input=args.input, backbone=args.backbone, seed=args.seed, best_val_dice_thr05=best,
                              epochs_run=ep, bs=args.bs, lr=args.lr))
    print(f"[ok] best val Dice {best:.4f} -> {wpath}")


def cmd_predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = dc.index()
    use_depth = args.input == "rgbd"
    tag, wpath, cpath = names(args)
    if not os.path.exists(wpath):
        sys.exit(f"{wpath} not found -- run  python step2c_segformer.py train --input {args.input} --seed {args.seed}  first")
    model = build_model(args.backbone, 4 if use_depth else 3)
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.to(device)
    cfg = json.load(open(cpath)) if os.path.exists(cpath) else {}
    # 1) threshold + min-area chosen on VAL (never on test)
    va = dc.split_ids("val")
    dl_va = DataLoader(PotholeSet(va, idx, use_depth, False), batch_size=args.bs, shuffle=False, num_workers=args.workers)
    probs_va = predict_probs(model, dl_va, device, tta=not args.no_tta)
    gts_va = dc.gt_masks_for(va, idx)
    grid = [(t, a) for t in (0.3, 0.4, 0.5, 0.6, 0.7) for a in (100, 300, 800)]
    scores = {(t, a): dc.mean_dice(probs_to_masks(probs_va, t, a), gts_va) for t, a in grid}
    (thr, min_area), dv = max(scores.items(), key=lambda kv: kv[1])
    print(f"val: chosen threshold {thr}, min area {min_area} px -> val Dice {dv:.4f}")
    cfg.update(threshold=thr, min_area=min_area, val_dice=dv, tta=not args.no_tta)
    dc.write_json(cpath, cfg)
    for split in args.splits.split(","):
        ids = dc.split_ids(split)
        probs = probs_va if split == "val" else predict_probs(
            model, DataLoader(PotholeSet(ids, idx, use_depth, False), batch_size=args.bs, shuffle=False,
                              num_workers=args.workers), device, tta=not args.no_tta)
        masks = probs_to_masks(probs, thr, min_area)
        dc.save_masks(dc.mask_path(tag, split), ids, [masks[i] for i in ids])
        dc.save_probs(dc.mask_path(tag, split).replace(".npz", "_probs.npz"), ids, [probs[i] for i in ids])
        gts = dc.gt_masks_for(ids, idx)
        print(f"[ok] {split}: {len(ids)} masks -> {dc.mask_path(tag, split)}   Dice {dc.mean_dice(masks, gts):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--input", default="rgbd", choices=["rgb", "rgbd"])
    ap.add_argument("--backbone", default="nvidia/segformer-b2-finetuned-ade-512-512",
                    help="any Hugging Face SegFormer checkpoint, e.g. nvidia/mit-b2 or nvidia/segformer-b3-finetuned-ade-512-512")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--splits", default="val,test", help="splits to predict")
    ap.add_argument("--no-tta", action="store_true", help="disable flip test-time augmentation")
    args = ap.parse_args()
    (cmd_train if args.cmd == "train" else cmd_predict)(args)


if __name__ == "__main__":
    main()
