"""
dl_common.py  --  shared helpers for the NEW deep-learning / foundation-model steps (2c, 2d, 2e, 3b, 4b, 5).

Nothing in here changes the existing pipeline: it only IMPORTS pothole_common.py and adds:
  * whole-image road-plane fit that does NOT use any pothole mask (safe as network input / prompt source)
  * relative-depth map cache   (cache/reldepth/<image_id>.npz)
  * depth "blobs" = regions below the road plane, used to prompt SAM 2
  * prompts (box + positive/negative points) from any binary mask
  * mask files in the SAME packed format as step2_segment.py  (ids, packed)  so step3 can read them

New mask files live in   outputs/masks/<method>_<split>.npz
"""
import os, json
import numpy as np
import cv2
import pandas as pd
import pothole_common as pc

MASK_DIR = os.path.join(pc.OUT, "masks")
MODEL_DIR = os.path.join(pc.OUT, "models")
RELDEPTH_CACHE = os.path.join(pc.CACHE, "reldepth")

# relative depth -> network channel:  clip to [REL_MIN, REL_MAX] cm, then scale to 0..1
REL_MIN, REL_MAX = -4.0, 12.0          # same range as the labelling colour map (-4 .. +12 cm)
REL_ROAD = (0.0 - REL_MIN) / (REL_MAX - REL_MIN)   # value used where depth is invalid (= "road level")


# ====================================================================== ids / splits
def split_ids(split):
    sp = pd.read_csv(pc.SPLITS)
    if split == "all":
        return list(sp.image_id)
    return list(sp.image_id[sp.split == split])


def index():
    return pc.load_index().set_index("image_id")


# ====================================================================== mask files (same format as step2)
def save_masks(path, ids, masks):
    """masks: list/array of HxW {0,1} uint8 (480x640). Writes ids + packed bits like step2_segment.py."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    packed = np.stack([np.packbits((np.asarray(m) > 0).astype(np.uint8).ravel()) for m in masks])
    np.savez_compressed(path, ids=np.array([str(i) for i in ids]), packed=packed)


def load_masks(path):
    """-> dict image_id -> HxW uint8 mask"""
    z = np.load(path)
    return {str(i): np.unpackbits(pk)[:pc.H * pc.W].reshape(pc.H, pc.W) for i, pk in zip(z["ids"], z["packed"])}


def mask_path(method, split):
    return os.path.join(MASK_DIR, f"{method}_{split}.npz")


def save_probs(path, ids, probs):
    """probabilities 0..1 (HxW float) stored as uint8 0..255 to keep files small."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.stack([np.clip(np.asarray(p) * 255.0 + 0.5, 0, 255).astype(np.uint8) for p in probs])
    np.savez_compressed(path, ids=np.array([str(i) for i in ids]), probs=arr)


def load_probs(path):
    z = np.load(path)
    return {str(i): p.astype(np.float32) / 255.0 for i, p in zip(z["ids"], z["probs"])}


# ====================================================================== mask-free road plane
def fit_road_plane(d, iters=6, max_pts=30000, seed=0):
    """Quadratic road surface fitted to ALL valid depth pixels of the image with iterative trimming.
    Potholes are a minority of pixels and lie BELOW the road (larger distance), so they are trimmed away.
    Unlike pc.rel_depth() this needs NO mask -> it can be used as network input / SAM prompt source
    without leaking the ground truth.
    Returns (rel, rms, ok). rel > 0 = deeper than the road (same sign convention as pc.rel_depth)."""
    h, w = d.shape
    ys, xs = np.nonzero(np.isfinite(d))
    if len(xs) < 5000:
        return np.full_like(d, np.nan), float("nan"), False
    if len(xs) > max_pts:
        sel = np.random.default_rng(seed).choice(len(xs), max_pts, replace=False)
        ys, xs = ys[sel], xs[sel]
    A = pc._design(xs.astype(np.float64), ys.astype(np.float64), w, h)
    z = d[ys, xs].astype(np.float64)
    keep = np.ones(len(z), bool)
    c = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(iters):
        r = z - A @ c
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        # asymmetric trim: potholes (r > 0) are cut harder than bumps/stones (r < 0)
        keep = (r < 2.0 * s) & (r > -3.0 * s)
        if keep.sum() < 2000:
            break
        c = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    rms = float(np.sqrt(np.mean((z[keep] - A[keep] @ c) ** 2)))
    yy, xx = np.mgrid[0:h, 0:w]
    base = (pc._design(xx.ravel().astype(np.float64), yy.ravel().astype(np.float64), w, h) @ c).reshape(h, w)
    rel = (d - base).astype(np.float32)
    valid_frac = float(np.isfinite(d).mean())
    ok = (rms < pc.RMS_MAX) and (valid_frac > 0.5)
    return rel, rms, ok


def rel_depth_cached(iid, depth_path):
    """Relative depth (cm, float32 480x640, NaN invalid) + rms + ok, cached on disk."""
    os.makedirs(RELDEPTH_CACHE, exist_ok=True)
    f = os.path.join(RELDEPTH_CACHE, f"{iid}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["rel"].astype(np.float32), float(z["rms"]), bool(z["ok"])
    d = pc.load_depth_cm(depth_path)
    d, _ = pc.clean_depth(d)
    rel, rms, ok = fit_road_plane(d)
    np.savez_compressed(f, rel=rel.astype(np.float16), rms=rms, ok=ok)
    return rel, rms, ok


def rel_to_channel(rel):
    """Relative depth (cm) -> 0..1 network channel. NaN -> road level."""
    x = (np.clip(rel, REL_MIN, REL_MAX) - REL_MIN) / (REL_MAX - REL_MIN)
    return np.where(np.isfinite(rel), x, REL_ROAD).astype(np.float32)


# ====================================================================== depth blobs (SAM 2 prompts)
def depth_blobs(rel, thr_cm=0.8, min_area=800, max_frac=0.45, min_peak_cm=1.5, top_k=2):
    # defaults chosen on VAL: thr 0.8 cm / top-2 -> a blob lies mostly on the pothole in ~90% of images
    """Connected regions lying more than thr_cm below the road plane.
    Returns list of dicts (mask, box[x0,y0,x1,y1], peak (x,y), volume), largest 'volume' first."""
    if rel is None or not np.isfinite(rel).any():
        return []
    r = np.where(np.isfinite(rel), rel, 0).astype(np.float32)
    r = cv2.medianBlur(r, 5)
    m = (r > thr_cm).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, pc_ell(7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, pc_ell(15))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < min_area or area > max_frac * m.size:
            continue
        bm = (lab == k)
        vals = r[bm]
        peak = float(vals.max())
        if peak < min_peak_cm:
            continue
        x, y, w, h = st[k, :4]
        rr = np.where(bm, r, -1e9)
        py, px = np.unravel_index(np.argmax(rr), rr.shape)
        out.append(dict(mask=bm.astype(np.uint8), box=[int(x), int(y), int(x + w - 1), int(y + h - 1)],
                        peak=(int(px), int(py)), peak_cm=peak, volume=float(vals.sum())))
    out.sort(key=lambda b: -b["volume"])
    return out[:top_k]


def pc_ell(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k), int(k)))


# ====================================================================== prompts from any mask
def components(mask, min_area=300):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return [(lab == k).astype(np.uint8) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area]


def prompts_from_mask(comp, prob=None, pad_frac=0.05, n_pos=2, n_neg=2, rng=None):
    """One connected component -> SAM prompt.
    box  = bounding box padded by pad_frac of its size
    pos  = interior points (distance-transform maximum, + highest-probability point if prob given)
    neg  = points on a ring just outside the component (lowest probability first if prob given)
    Returns box (4,), points (N,2) as (x,y), labels (N,) 1=pos 0=neg."""
    rng = rng or np.random.default_rng(0)
    ys, xs = np.nonzero(comp)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pw, ph = (x1 - x0 + 1) * pad_frac, (y1 - y0 + 1) * pad_frac
    box = np.array([max(0, x0 - pw), max(0, y0 - ph), min(pc.W - 1, x1 + pw), min(pc.H - 1, y1 + ph)], np.float32)
    dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
    pts, labs = [], []
    py, px = np.unravel_index(np.argmax(dt), dt.shape)
    pts.append((px, py)); labs.append(1)
    if n_pos > 1:
        if prob is not None:
            pr = np.where(comp > 0, prob, -1)
            # second positive: best probability point not too close to the first
            far = dt < 0.5 * dt.max()
            cand = np.where(far & (comp > 0), pr, -1)
            if cand.max() > 0:
                qy, qx = np.unravel_index(np.argmax(cand), cand.shape)
                pts.append((qx, qy)); labs.append(1)
        else:
            inner = np.argwhere(dt > 0.5 * dt.max())
            if len(inner):
                qy, qx = inner[rng.integers(len(inner))]
                pts.append((qx, qy)); labs.append(1)
    if n_neg > 0:
        ring = (cv2.dilate(comp, pc_ell(41)) > 0) & ~(cv2.dilate(comp, pc_ell(15)) > 0)
        rr = np.argwhere(ring)
        if len(rr):
            if prob is not None:
                order = np.argsort(prob[rr[:, 0], rr[:, 1]])
                rr = rr[order[:max(len(order) // 4, 1)]]
            pick = rr[rng.choice(len(rr), size=min(n_neg, len(rr)), replace=False)]
            for qy, qx in pick:
                pts.append((qx, qy)); labs.append(0)
    return box, np.array(pts, np.float32), np.array(labs, np.int32)


def prompts_from_blob(blob, rng=None, n_neg=2):
    """Depth blob -> SAM prompt: blob box (padded), deepest point + blob interior point, negatives outside."""
    box, pts, labs = prompts_from_mask(blob["mask"], prob=None, pad_frac=0.08, n_pos=2, n_neg=n_neg, rng=rng)
    pts[0] = blob["peak"]                    # first positive = deepest pixel
    return box, pts, labs


# ====================================================================== post-processing / metrics
def clean_mask(m, min_area=300, fill_holes=True):
    m = (np.asarray(m) > 0).astype(np.uint8)
    out = np.zeros_like(m)
    for c in components(m, min_area):
        if fill_holes:
            cs, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(c, cs, -1, 1, -1)
        out |= c
    return out


def gt_masks_for(ids, idx=None):
    idx = idx if idx is not None else index()
    return {i: pc.gt_mask(idx.at[i, "label_path"])[0] for i in ids}


def mean_dice(pred, gts):
    ds = [pc.dice_iou(pred[i], gts[i])[0] for i in gts if i in pred]
    return float(np.mean(ds)) if ds else float("nan")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
