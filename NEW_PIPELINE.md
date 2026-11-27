# New pipeline: SegFormer, depth-prompted SAM 2, SAM 2 refinement, gradient-boosted severity

These files are **additions only**. None of your existing scripts or outputs are changed. The new scripts
import your `pothole_common.py`, `step3_features.py` and `step4_severity.py` and reuse their functions.

## 1. Where to put the files

Copy every file below into the **same folder as `pothole_common.py`** (your repo root):

| File | What it does | Needs GPU? |
|---|---|---|
| `dl_common.py` | shared helpers: road-plane fit with no mask, relative-depth cache, depth blobs, prompts, mask files | no |
| `step2c_segformer.py` | **SegFormer** segmentation, RGB or RGB + relative depth (4 channels) | yes |
| `step2d_sam2_depth.py` | **Depth-prompted SAM 2**: depth blobs → prompts → SAM 2 masks (+ decoder fine-tuning) | yes |
| `step2e_sam2_refine.py` | **SegFormer → SAM 2** boundary refinement | yes |
| `step2f_depth_only.py` | ablation: depth blobs alone as the mask (shows what SAM 2 adds) | no |
| `step3b_features_any.py` | runs your Step 3 features on any segmenter's masks | no |
| `step4b_severity_ml.py` | gradient boosting (CatBoost) + ridge + your formula, human-ceiling comparison | no |
| `step5_compare_all.py` | final tables: segmentation + severity, for the paper | no |
| `requirements_dl.txt` | extra packages | – |

New outputs go into new sub-folders only: `outputs/masks/`, `outputs/models/`, `outputs/features/`,
`outputs/severity_ml/`, `outputs/final/`, plus `cache/reldepth/`.

## 2. Before you start (recommended, uses your own scripts)

1. Merge **all 4** labellers (your current `severity_labels.csv` was made from 3):
   `python merge_labels.py labels_A.xlsx labels_B.xlsx labels_C.xlsx labels_D.xlsx`
2. Ground-truth features for every split (needed for the test split too):
   `python step3_features.py --split all --gt-only --workers 4`
3. Classical masks for val and test (you already have these in `outputs/pred_masks_val/test.npz`).

## 3. Run order

### On a GPU (Google Colab, T4)
```bash
pip install -q transformers catboost tabulate "git+https://github.com/facebookresearch/sam2.git"

# (a) SegFormer: RGB-D (main) and RGB (ablation)     ~30-60 min each
python step2c_segformer.py train   --input rgbd --seed 1
python step2c_segformer.py predict --input rgbd --seed 1
python step2c_segformer.py train   --input rgb  --seed 1
python step2c_segformer.py predict --input rgb  --seed 1

# (b) depth-prompted SAM 2                              ~30-45 min train, ~10 min predict
python step2d_sam2_depth.py predict --zero-shot                 # ablation: SAM 2 without fine-tuning
python step2d_sam2_depth.py train   --seed 1                    # fine-tune prompt encoder + mask decoder
python step2d_sam2_depth.py predict --seed 1

# (c) SegFormer -> SAM 2 refinement (uses the fine-tuned decoder from (b))
python step2e_sam2_refine.py --base segformer_rgbd_s1 --decoder-seed 1
```

### On any computer (CPU is fine)
```bash
python step2f_depth_only.py                                     # depth-only ablation masks
python step3b_features_any.py --method all --split val --workers 4
python step4b_severity_ml.py                                    # severity on VAL
python step5_compare_all.py                                     # tables on VAL
```

### Final test run: only once, after all choices are frozen
```bash
python step3b_features_any.py --method all --split test --workers 4
python step4b_severity_ml.py --test
python step5_compare_all.py --test
```
Then open `outputs/final/report_test.md`.

### Optional: 3 seeds for mean ± std (reviewers like it)
Repeat (a)–(c) with `--seed 2` and `--seed 3` (and `--base segformer_rgbd_s2 --decoder-seed 2`, …).
`step5_compare_all.py` groups `_s1/_s2/_s3` automatically and prints mean ± std.

## 4. Adding your YOLOv8 masks to the comparison

In your YOLO script, after predicting a split, save the masks like this. They will then appear in Steps 3b, 4b and 5:
```python
import dl_common as dc
ids = dc.split_ids("test")                     # or "val"
masks = [your_binary_mask_480x640[i] for i in ids]   # uint8 {0,1}, union of all YOLO instances
dc.save_masks(dc.mask_path("yolov8", "test"), ids, masks)
```
Use the **same split** (`splits.csv`) so the comparison is fair. Quote the benchmark paper's own numbers
separately: they used a different 844/156 split.

## 5. What each method name in the tables means

| name | segmentation |
|---|---|
| `classical` | your step2 pipeline |
| `prior_mask_baseline` | average training mask (sanity baseline, every method must beat it) |
| `depth_only` | depth blobs below the fitted road plane, no learning |
| `segformer_rgb_s1` / `segformer_rgbd_s1` | SegFormer-B2, RGB / RGB + relative depth |
| `sam2_depth_zs` / `sam2_depth_s1` | depth-prompted SAM 2, zero-shot / fine-tuned decoder |
| `segformer_rgbd_s1_sam2` | SegFormer RGB-D refined by SAM 2 |
| `yolov8` | your YOLO masks (if you save them as in section 4) |

| severity method | |
|---|---|
| `formula_fixed`, `formula_tuned` | your step4 formula (unchanged) |
| `ridge` | linear model on all Step 3 features |
| `gbm` | CatBoost (falls back to LightGBM / scikit-learn if CatBoost isn't installed) |

## 6. If something fails
* `step2d ... train` crashes inside `decoder_forward`: SAM 2's internal API may differ in your version.
  `predict --zero-shot` still works. Send the error message and it can be fixed.
* Out of GPU memory: use `--bs 4` for SegFormer, or `--sam facebook/sam2.1-hiera-tiny`.
* Windows + DataLoader errors: add `--workers 0` to step2c.
* Test-split rule: never choose settings by looking at test numbers. Every threshold and hyper-parameter
  in these scripts is chosen on train/val only.
