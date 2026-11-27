"""
step4b_severity_ml.py  --  NEW severity models, compared with YOUR Step 4 formula on the SAME labels/features.

Severity methods (all fitted on TRAIN ground-truth-mask features, or TRAIN+VAL with --test):
  formula_fixed / formula_tuned   your step4_severity.py formula (imported, unchanged)
  ridge                           linear regression on all Step 3 features (simple baseline)
  gbm                             gradient-boosted trees on all Step 3 features:
                                  CatBoost if installed, else LightGBM, else scikit-learn HistGradientBoosting
                                  - target = continuous merged severity (target_cont), labeller confidence as weight
                                  - hyper-parameters by GROUPED 5-fold CV (time groups from splits.csv -> no leakage)
                                  - class cut-points fitted on out-of-fold predictions (maximise quadratic kappa)
                                  - final model = average of 5 seeds
Each method is evaluated on the eval split using features from the ground-truth masks (upper bound) and from
EVERY segmenter whose features exist (outputs/features/features_<method>_<split>.csv, from step3b).

Also reports the HUMAN CEILING (leave-one-labeller-out): each labeller vs the mean of the other labellers,
and every model vs the same leave-one-out consensus. Model ~ labeller  ->  "human-level agreement".

    python step4b_severity_ml.py                 # fit on train, evaluate on val
    python step4b_severity_ml.py --test          # FINAL: fit on train+val, evaluate on test ONCE

Outputs (outputs/severity_ml/):
    results_<split>.csv          every severity method x every mask source, with bootstrap 95% CIs
    human_ceiling_<split>.csv    leave-one-labeller-out comparison
    scores_<split>.csv           per-image predicted score/class
    importance_<split>.csv/.png  which features drive the gbm (SHAP if CatBoost, else permutation importance)
    config_<split>.json          chosen hyper-parameters, thresholds, model backend
"""
import argparse, os, sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
import pothole_common as pc
import step4_severity as s4

OUTD = os.path.join(pc.OUT, "severity_ml")
FEAT_DIR = os.path.join(pc.OUT, "features")
DROP_COLS = {"image_id", "error"}

try:
    from catboost import CatBoostRegressor
    BACKEND = "catboost"
except ImportError:
    try:
        from lightgbm import LGBMRegressor
        BACKEND = "lightgbm"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        BACKEND = "sklearn_hgb"


# ====================================================================== data
def clean_features(F):
    """Remove physically impossible depth values (sensor glitches, e.g. 6413 cm) -> NaN. Trees handle NaN."""
    F = F.copy()
    for c in F.columns:
        if c.startswith("depth_") and c not in ("depth_ok", "depth_valid_frac"):
            v = F[c].astype(float)
            F.loc[(v > 30) | (v < -5), c] = np.nan
    return F


def load_gt(split):
    p = os.path.join(pc.OUT, f"features_gt_{split}.csv")
    if not os.path.exists(p):
        sys.exit(f"{p} not found. Run  python step3_features.py --split all --gt-only  first")
    return pd.read_csv(p)


def raters(labels_path):
    df = pd.read_excel(labels_path) if labels_path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(labels_path)
    sc = [c for c in df.columns if c.lower().startswith("score")]
    cf = [c for c in df.columns if c.lower().startswith("conf")]
    return df, sc, cf


def sample_weights(df, conf_cols):
    w = np.ones(len(df))
    if conf_cols:
        w = df[conf_cols].astype(float).mean(axis=1).fillna(2).values / 3.0
    if "high_disagreement" in df:
        w = w * np.where(df["high_disagreement"].astype(bool), 0.5, 1.0)
    return w


# ====================================================================== models
def make_gbm(p, seed):
    if BACKEND == "catboost":
        return CatBoostRegressor(depth=p["depth"], learning_rate=p["lr"], iterations=p["iters"], l2_leaf_reg=p["l2"],
                                 loss_function="RMSE", random_seed=seed, verbose=0, allow_writing_files=False)
    if BACKEND == "lightgbm":
        return LGBMRegressor(max_depth=p["depth"], num_leaves=2 ** p["depth"] - 1, learning_rate=p["lr"],
                             n_estimators=p["iters"], reg_lambda=p["l2"], min_child_samples=15, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    return HistGradientBoostingRegressor(max_depth=p["depth"], learning_rate=p["lr"], max_iter=p["iters"],
                                         l2_regularization=p["l2"], min_samples_leaf=15, random_state=seed)


def make_ridge(p=None, seed=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))


class Bag:
    """Average of several seeds."""
    def __init__(self, maker, p, seeds):
        self.models = [maker(p, s) for s in seeds]

    def fit(self, X, y, w):
        for m in self.models:
            try:
                m.fit(X, y, sample_weight=w)
            except (TypeError, ValueError):           # pipelines need the step name
                m.fit(X, y, ridgecv__sample_weight=w)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def oof_predict(maker, p, X, y, w, groups, seeds=(0,)):
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        oof[te] = Bag(maker, p, seeds).fit(X.iloc[tr], y[tr], w[tr]).predict(X.iloc[te])
    return oof


# ====================================================================== evaluation helpers
def boot_ci_stat(fn, *arrays, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(arrays[0])
    vals = []
    for _ in range(n):
        k = rng.integers(0, N, N)
        try:
            vals.append(fn(*[a[k] for a in arrays]))
        except Exception:
            pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def evaluate(score, cls, tc, tk):
    r = s4.agreement(score, cls, tc, tk)
    lo, hi = boot_ci_stat(lambda a, b: spearmanr(a, b)[0], score, tc)
    klo, khi = boot_ci_stat(lambda a, b: cohen_kappa_score(a, b, weights="quadratic"), tk, cls)
    r.update(spearman_ci=f"{lo:.3f}-{hi:.3f}", kappa_ci=f"{klo:.3f}-{khi:.3f}")
    return r


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="severity_labels.csv")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    ev = "test" if args.test else "val"
    fit_splits = ["train", "val"] if args.test else ["train"]
    print(f"gbm backend: {BACKEND}" + ("" if BACKEND == "catboost" else "   (pip install catboost to use CatBoost)"))

    lab = s4.load_labels(args.labels)
    raw, score_cols, conf_cols = raters(args.labels)
    extra = [c for c in ["high_disagreement"] + conf_cols if c in raw.columns]
    lab = lab.merge(raw[["image_id"] + extra], on="image_id", how="left")
    groups_all = pd.read_csv(pc.SPLITS).set_index("image_id")["group"]

    fit = pd.concat([load_gt(s) for s in fit_splits], ignore_index=True).merge(lab, on="image_id")
    feat_cols = [c for c in load_gt(fit_splits[0]).columns if c not in DROP_COLS]
    feat_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(fit[c])]
    Xf = clean_features(fit[feat_cols])
    yf, kf = fit.target_cont.values, fit.target_class.values
    wf = sample_weights(fit, conf_cols)
    gf = groups_all.loc[fit.image_id].values
    print(f"fit on {'+'.join(fit_splits)}: {len(fit)} images, {len(feat_cols)} features")

    # ---------------- gbm: hyper-parameters by grouped CV
    grid = [dict(depth=d, lr=0.03, iters=it, l2=3.0) for d in (3, 4, 6) for it in (300, 600, 1000)]
    cv = []
    for p in grid:
        oof = oof_predict(make_gbm, p, Xf, yf, wf, gf)
        cv.append((spearmanr(oof, yf)[0], p, oof))
        print(f"  cv {p}: Spearman {cv[-1][0]:.3f}")
    rho_best, p_best, oof_best = max(cv, key=lambda t: t[0])
    t_gbm, k_oof = s4.fit_thresholds(oof_best, kf)
    print(f"gbm chosen {p_best} (grouped-CV Spearman {rho_best:.3f}, OOF kappa {k_oof:.3f}), thresholds {np.round(t_gbm, 3)}")
    gbm = Bag(make_gbm, p_best, range(args.seeds)).fit(Xf, yf, wf)

    oof_r = oof_predict(make_ridge, None, Xf, yf, wf, gf)
    t_ridge, _ = s4.fit_thresholds(oof_r, kf)
    ridge = Bag(make_ridge, None, [0]).fit(Xf, yf, wf)

    # ---------------- your formula (step4_severity), fitted exactly as step4 does
    fit_f = fit[~fit.low_conf_only.astype(bool)]
    P_fit, ref = s4.build_pillars(fit_f)
    w_fixed = {n: 1.0 / len(s4.PNAMES) for n in s4.PNAMES}
    t_fixed, _ = s4.fit_thresholds(s4.apply_formula(P_fit, w_fixed, [0, 0])[0], fit_f.target_class.values)
    w_tuned, _ = s4.fit_weights(P_fit, fit_f.target_cont.values)
    t_tuned, _ = s4.fit_thresholds(s4.apply_formula(P_fit, w_tuned, [0, 0])[0], fit_f.target_class.values)

    def predict_all(F):
        X = clean_features(F.reindex(columns=feat_cols))
        out = {}
        s = gbm.predict(X); out["gbm"] = (s, np.digitize(s, t_gbm) + 1)
        s = ridge.predict(X); out["ridge"] = (s, np.digitize(s, t_ridge) + 1)
        P = s4.build_pillars(F, ref)
        out["formula_fixed"] = s4.apply_formula(P, w_fixed, t_fixed)
        out["formula_tuned"] = s4.apply_formula(P, w_tuned, t_tuned)
        return out

    # ---------------- evaluate on every mask source
    sources = {"ground_truth_mask": load_gt(ev)}
    for f in sorted(glob.glob(os.path.join(FEAT_DIR, f"features_*_{ev}.csv"))):
        sources[os.path.basename(f)[len("features_"): -len(f"_{ev}.csv")]] = pd.read_csv(f)
    common = set.intersection(*[set(F.image_id) for F in sources.values()]) & set(lab.image_id)
    print(f"evaluating on {ev}: {len(common)} images common to {len(sources)} mask sources: {list(sources)}")
    rows, scores = [], []
    preds_store = {}
    for src, F in sources.items():
        F = F[F.image_id.isin(common)].merge(lab, on="image_id").sort_values("image_id").reset_index(drop=True)
        for meth, (s, c) in predict_all(F).items():
            r = evaluate(s, c, F.target_cont.values, F.target_class.values)
            r.update(mask_source=src, severity_method=meth)
            rows.append(r)
            preds_store[(src, meth)] = (F.image_id.values, s, c)
            scores.append(pd.DataFrame(dict(image_id=F.image_id, mask_source=src, severity_method=meth, score=s,
                                            pred_class=c, target_class=F.target_class, target_cont=F.target_cont)))
    cols = ["mask_source", "severity_method", "n", "spearman", "spearman_ci", "kendall_tau", "weighted_kappa",
            "kappa_ci", "exact_acc", "within1_acc"]
    R = pd.DataFrame(rows)[cols]
    R.to_csv(os.path.join(OUTD, f"results_{ev}.csv"), index=False)
    pd.concat(scores).round(4).to_csv(os.path.join(OUTD, f"scores_{ev}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"\n=== SEVERITY AGREEMENT WITH HUMAN LABELS ({ev}) ===")
    print(R.to_string(index=False))

    # ---------------- human ceiling: leave-one-labeller-out
    if len(score_cols) >= 3:
        H = raw[raw.image_id.isin(common)].sort_values("image_id").reset_index(drop=True)
        S = H[score_cols].astype(float).values
        hrows = []
        for k, col in enumerate(score_cols):
            others = np.nanmean(np.delete(S, k, axis=1), axis=1)
            oc = np.clip(np.round(others), 1, 3).astype(int)
            ok = np.isfinite(S[:, k]) & np.isfinite(others)
            hrows.append(dict(who=f"labeller {col}", vs="mean of other labellers", left_out=col,
                              spearman=spearmanr(S[ok, k], others[ok])[0],
                              weighted_kappa=cohen_kappa_score(oc[ok], S[ok, k].astype(int), weights="quadratic")))
            for (src, meth), (ids, s, c) in preds_store.items():
                if meth not in ("gbm", "formula_tuned"):
                    continue
                pos = pd.Series(range(len(H)), index=H.image_id).loc[ids].values
                hrows.append(dict(who=f"{meth} ({src})", vs="mean of other labellers", left_out=col,
                                  spearman=spearmanr(s, others[pos])[0],
                                  weighted_kappa=cohen_kappa_score(oc[pos], c, weights="quadratic")))
        HC = pd.DataFrame(hrows).groupby("who", sort=False)[["spearman", "weighted_kappa"]].mean().round(3)
        HC = pd.concat([HC[HC.index.str.startswith("labeller")], HC[~HC.index.str.startswith("labeller")]])
        HC.loc["labellers (average)"] = HC[HC.index.str.startswith("labeller")].mean().round(3)
        HC.to_csv(os.path.join(OUTD, f"human_ceiling_{ev}.csv"))
        print(f"\n=== HUMAN CEILING (leave-one-labeller-out, averaged over {len(score_cols)} labellers) ===")
        print(HC.to_string())
        print("(a model row close to the 'labeller' rows = agrees with the other labellers about as well as one more labeller would)")
    else:
        print(f"\n(human ceiling skipped: labels file has {len(score_cols)} score_* columns, need >= 3)")

    # ---------------- importance (on eval GT features)
    Fg = sources["ground_truth_mask"]
    Fg = Fg[Fg.image_id.isin(common)].merge(lab, on="image_id")
    Xg = clean_features(Fg.reindex(columns=feat_cols))
    if BACKEND == "catboost":
        from catboost import Pool
        sh = np.mean([np.abs(m.get_feature_importance(Pool(Xg), type="ShapValues")[:, :-1]).mean(0) for m in gbm.models], axis=0)
        imp = pd.Series(sh, index=feat_cols, name="mean_abs_shap")
    else:
        from sklearn.inspection import permutation_importance
        Xi = Xg.fillna(Xf.median())
        pi = permutation_importance(gbm.models[0], Xi, Fg.target_cont.values, n_repeats=10, random_state=0,
                                    scoring=lambda est, X, y: spearmanr(est.predict(X), y)[0])
        imp = pd.Series(pi.importances_mean, index=feat_cols, name="permutation_drop_in_spearman")
    imp = imp.sort_values(ascending=False)
    imp.round(4).to_csv(os.path.join(OUTD, f"importance_{ev}.csv"))
    print("\ntop features (gbm):", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(8).items()))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(top.index, top.values, color="#4C72B0")
        ax.set_xlabel(imp.name.replace("_", " ")); ax.set_title(f"gbm feature importance ({ev}, GT masks)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUTD, f"importance_{ev}.png"), dpi=130); plt.close(fig)
    except Exception as ex:
        print("(importance plot skipped:", ex, ")")

    json.dump(dict(backend=BACKEND, gbm_params=p_best, gbm_cv_spearman=float(rho_best), gbm_thresholds=list(map(float, t_gbm)),
                   ridge_thresholds=list(map(float, t_ridge)), formula_tuned_weights=w_tuned, fit_splits=fit_splits,
                   features=feat_cols), open(os.path.join(OUTD, f"config_{ev}.json"), "w"), indent=2)
    print(f"\n[ok] results in {OUTD}")


if __name__ == "__main__":
    main()
