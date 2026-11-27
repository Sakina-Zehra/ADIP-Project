"""
step5_compare_all.py  --  the final comparison tables for the paper.

SEGMENTATION (every mask file found for the split):
    Dice / IoU per image (mean + bootstrap 95% CI), pixel precision / recall, boundary F1 (6 px tolerance),
    instance-level precision / recall / F1 at IoU >= 0.5 (closest to the P/R reported in the YOLOv8 PothRGBD paper),
    measurement error vs ground-truth masks (depth_max in cm, area in %) if step3b features exist,
    plus a "prior mask" baseline (average training mask) -- every method should clearly beat it.
    Methods with several seeds (..._s1, _s2, ...) are also summarised as mean +- std over seeds.
SEVERITY: copies outputs/severity_ml/results_<split>.csv and human_ceiling_<split>.csv (from step4b).

    python step5_compare_all.py            # val (use while developing)
    python step5_compare_all.py --test     # FINAL test table (only after everything is frozen)

Writes outputs/final/segmentation_<split>.csv, segmentation_by_method_<split>.csv, report_<split>.md
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, cv2
import pothole_common as pc
import dl_common as dc

FINAL = os.path.join(pc.OUT, "final")
BENCH = "Yurdakul & Tasdemir (YOLOv8n-seg / enhanced, own 844/156 split): precision 91.9 / 93.7 %, recall 85.2 / 90.4 %, mAP@50 91.9 / 93.8 %"


def sources(split):
    out = {}
    c = os.path.join(pc.OUT, f"pred_masks_{split}.npz")
    if os.path.exists(c):
        out["classical"] = c
    for f in sorted(glob.glob(os.path.join(dc.MASK_DIR, f"*_{split}.npz"))):
        out[os.path.basename(f)[: -len(f"_{split}.npz")]] = f
    return out


def boundary_f1(pred, gt, tol=6):
    """boundary F1 with a tolerance of ~0.75% of the image diagonal (6 px at 640x480), the usual BF-score setting"""
    def edge(m):
        m = (m > 0).astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    ep, eg = edge(pred), edge(gt)
    if not ep.any() and not eg.any():
        return 1.0
    if not ep.any() or not eg.any():
        return 0.0
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dg[ep] <= tol).mean()); rec = float((dp[eg] <= tol).mean())
    return 2 * prec * rec / max(prec + rec, 1e-9)


def instances_gt(label_path):
    polys, _ = pc.read_polygons(label_path)
    out = []
    for p in polys:
        m = np.zeros((pc.H, pc.W), np.uint8); cv2.fillPoly(m, [p], 1)
        if m.sum() > 0:
            out.append(m)
    return out


def match(pred_inst, gt_inst, thr=0.5):
    """greedy one-to-one matching by IoU -> tp, fp, fn"""
    if not pred_inst or not gt_inst:
        return 0, len(pred_inst), len(gt_inst)
    M = np.array([[pc.dice_iou(p, g)[1] for g in gt_inst] for p in pred_inst])
    tp, used_p, used_g = 0, set(), set()
    for k in np.argsort(-M, axis=None):
        i, j = np.unravel_index(k, M.shape)
        if M[i, j] < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); tp += 1
    return tp, len(pred_inst) - tp, len(gt_inst) - tp


def measurement_error(method, split):
    fp = os.path.join(pc.OUT, "features", f"features_{method}_{split}.csv")
    fg = os.path.join(pc.OUT, f"features_gt_{split}.csv")
    if not (os.path.exists(fp) and os.path.exists(fg)):
        return {}
    M = pd.read_csv(fg).merge(pd.read_csv(fp), on="image_id", suffixes=("_g", "_p"))
    out = {}
    ok = (M.depth_ok_g > 0) & (M.depth_ok_p > 0) & M.depth_max_g.between(-5, 30) & M.depth_max_p.between(-5, 30)
    if ok.sum() > 5:
        out["depth_max_abs_err_cm_median"] = float((M.depth_max_p - M.depth_max_g)[ok].abs().median())
        out["n_depth"] = int(ok.sum())
    a = M.area_cm2_g.notna() & M.area_cm2_p.notna() & (M.area_cm2_g > 0)
    if a.sum() > 5:
        out["area_rel_err_median_pct"] = float(100 * ((M.area_cm2_p - M.area_cm2_g).abs() / M.area_cm2_g)[a].median())
    return out


def evaluate(name, masks, ids, idx, gts, gti):
    rows = []
    for i in ids:
        p = masks.get(i, np.zeros((pc.H, pc.W), np.uint8))
        d, j = pc.dice_iou(p, gts[i])
        pi = dc.components(p, 300)
        tp, fp, fn = match(pi, gti[i])
        pb, gb = p > 0, gts[i] > 0
        rows.append(dict(image_id=i, dice=d, iou=j, bf1=boundary_f1(p, gts[i]), tp=tp, fp=fp, fn=fn,
                         ptp=float((pb & gb).sum()), pfp=float((pb & ~gb).sum()), pfn=float((~pb & gb).sum())))
    R = pd.DataFrame(rows)
    lo, hi = pc.boot_ci(R.dice.values)
    TP, FP, FN = R.tp.sum(), R.fp.sum(), R.fn.sum()
    ip, ir = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    return dict(method=name, n=len(R), dice=R.dice.mean(), dice_ci=f"{lo:.3f}-{hi:.3f}", iou=R.iou.mean(),
                pixel_precision=R.ptp.sum() / max(R.ptp.sum() + R.pfp.sum(), 1),
                pixel_recall=R.ptp.sum() / max(R.ptp.sum() + R.pfn.sum(), 1),
                boundary_f1=R.bf1.mean(), inst_precision_iou50=ip, inst_recall_iou50=ir,
                inst_f1_iou50=2 * ip * ir / max(ip + ir, 1e-9), hit_iou50=float((R.iou >= 0.5).mean()))


def table(df):
    try:
        return df.to_markdown(index=False)          # needs the 'tabulate' package
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    split = "test" if args.test else "val"
    os.makedirs(FINAL, exist_ok=True)
    idx = dc.index()
    ids = dc.split_ids(split)
    gts = dc.gt_masks_for(ids, idx)
    gti = {i: instances_gt(idx.at[i, "label_path"]) for i in ids}

    # prior-mask baseline: average TRAIN mask, threshold chosen on VAL
    tr = dc.split_ids("train")
    prior = np.mean([pc.gt_mask(idx.at[i, "label_path"])[0] for i in tr], axis=0)
    va = dc.split_ids("val"); gva = gts if split == "val" else dc.gt_masks_for(va, idx)
    tbest = max(np.arange(0.1, 0.9, 0.05), key=lambda t: dc.mean_dice({i: prior > t for i in va}, gva))
    rows = [evaluate("prior_mask_baseline", {i: (prior > tbest).astype(np.uint8) for i in ids}, ids, idx, gts, gti)]
    for name, f in sources(split).items():
        rows.append(dict(evaluate(name, dc.load_masks(f), ids, idx, gts, gti), **measurement_error(name, split)))
        print(f"  {name}: Dice {rows[-1]['dice']:.4f}")
    S = pd.DataFrame(rows).sort_values("dice", ascending=False)
    S.round(4).to_csv(os.path.join(FINAL, f"segmentation_{split}.csv"), index=False)
    # seeds -> mean +- std
    S["family"] = [re.sub(r"_s\d+", "", m) for m in S.method]
    num = ["dice", "iou", "boundary_f1", "inst_precision_iou50", "inst_recall_iou50", "inst_f1_iou50"]
    G = S.groupby("family")[num].agg(["mean", "std", "count"])
    G.columns = [f"{a}_{b}" for a, b in G.columns]
    G = G.sort_values("dice_mean", ascending=False)
    G.round(4).to_csv(os.path.join(FINAL, f"segmentation_by_method_{split}.csv"))

    pd.set_option("display.width", 250)
    show = ["method", "dice", "dice_ci", "iou", "boundary_f1", "inst_precision_iou50", "inst_recall_iou50",
            "inst_f1_iou50", "depth_max_abs_err_cm_median", "area_rel_err_median_pct"]
    show = [c for c in show if c in S.columns]
    lines = [f"# Final comparison ({split})", "", f"Benchmark paper: {BENCH}", "",
             "## Segmentation", "", table(S[show].round(3))]
    sev = os.path.join(pc.OUT, "severity_ml", f"results_{split}.csv")
    if os.path.exists(sev):
        R = pd.read_csv(sev)
        lines += ["", "## Severity vs merged human labels", "", table(R)]
    hc = os.path.join(pc.OUT, "severity_ml", f"human_ceiling_{split}.csv")
    if os.path.exists(hc):
        lines += ["", "## Human ceiling (leave-one-labeller-out)", "", table(pd.read_csv(hc))]
    open(os.path.join(FINAL, f"report_{split}.md"), "w").write("\n".join(lines))
    print("\n=== SEGMENTATION ===")
    print(S[show].round(3).to_string(index=False))
    if G["dice_count"].max() > 1:
        print("\n=== mean +- std over seeds ===")
        print(G[[c for c in G.columns if c.startswith(("dice_", "inst_f1"))]].round(4).to_string())
    print(f"\n[ok] {os.path.join(FINAL, f'report_{split}.md')}")


if __name__ == "__main__":
    main()
