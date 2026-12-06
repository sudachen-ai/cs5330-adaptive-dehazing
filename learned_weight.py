"""Learned weight map: fit the blend weight to the oracle weight instead of
hand-setting the score coefficients.

Run from the repository root after final_evaluation.py (about 10 minutes):
    python learned_weight.py

Idea
For a pixel, a blend with weight w has squared error |w*D - e|^2, where
D = dcp - hazy and e = gt - hazy. The best weight there is e.D / |D|^2, and
pixels where D is large matter more. We fit a model that predicts this weight
from local features, with sample weight |D|^2, then refine the predicted map
with the same guided filter as the hand-made weight map.

Features (all computed from the hazy image and its DCP output, never the GT):
the four existing ones (brightness, saturation, contrast, gradient), DCP
transmission, dark channel, vertical position in the image (sky is usually at
the top), and the local size of the DCP change |D|.

Protocol (same rules as final_evaluation.py)
- Training data: the 79 real-haze validation images only. RESIDE is never used
  for training or for any choice.
- Model choice (linear with pairwise products, or gradient-boosted trees):
  5-fold cross-validation on the validation images, grouped by scene,
  criterion mean SSIM.
- The chosen model is refit on all 79 validation images and evaluated once on
  the 20 test images and on RESIDE.
Outputs: evaluation_results/learned_weight/.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from skimage.color import rgb2lab

from dehaze import dark_channel, dcp, guided_filter, local_weights
from dehaze_with_blue_correction import correct_blue_tint
from final_evaluation import BLUE, DCP, ROOT, SPLITS, WEIGHT_CONFIGS, blend, load_rgb, metrics

OUT = Path("evaluation_results/learned_weight")
FEATURES = ["brightness", "saturation", "contrast", "gradient", "transmission",
            "dark_channel", "row", "dcp_change"]
STRIDE = 8          # training pixels: every 8th row and column
BASELINE_CFG = "b3"  # hand-made weight map selected on validation in final_evaluation.py
TUNED_ALPHA = 0.8    # single weight selected on validation in final_evaluation.py
MODELS = {
    "linear": lambda: make_pipeline(PolynomialFeatures(2, include_bias=False),
                                    StandardScaler(), Ridge(alpha=1.0)),
    "trees": lambda: HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=31,
                                                   learning_rate=0.1, random_state=0),
}


def items():
    rows = []
    for split, name in (("validation", "validation.csv"), ("test", "test.csv")):
        for r in pd.read_csv(SPLITS / name).itertuples():
            rows.append(dict(dataset=r.dataset, category=r.category, split=split,
                             scene=f"{r.dataset}/{r.scene_id}",
                             hazy=str(ROOT / r.hazy_path), gt=str(ROOT / r.gt_path)))
    for category in ("indoor", "outdoor"):
        for hp in sorted((ROOT / "RESIDE" / "hazy" / category).glob("*.jpg")):
            gp = ROOT / "RESIDE" / "GT" / category / hp.name.replace("_hazy_", "_GT_", 1)
            rows.append(dict(dataset="RESIDE", category=category, split="heldout",
                             scene=f"RESIDE/{category}/{hp.name}", hazy=str(hp), gt=str(gp)))
    return rows


def compute(item):
    """DCP output, hand-made weight map and the feature stack for one image."""
    hazy = load_rgb(item["hazy"])
    restored, transmission, _ = dcp(hazy, **DCP)
    w_hand, _, feats = local_weights(hazy, patch=DCP["patch"], radius=DCP["radius"],
                                     eps=DCP["eps"], **WEIGHT_CONFIGS[BASELINE_CFG])
    h, w = hazy.shape[:2]
    D = restored - hazy
    feats = dict(feats, transmission=transmission,
                 dark_channel=dark_channel(hazy, DCP["patch"]),
                 row=np.repeat(np.linspace(0, 1, h, dtype=np.float32)[:, None], w, axis=1),
                 dcp_change=cv2.boxFilter(np.sqrt((D * D).sum(axis=2)), -1, (15, 15)))
    X = np.stack([feats[k] for k in FEATURES], axis=-1).astype(np.float32)
    return hazy, restored, w_hand, X


def training_pixels(item):
    hazy, restored, _, X = compute(item)
    gt = load_rgb(item["gt"])
    D, e = restored - hazy, gt - hazy
    dd = (D * D).sum(axis=2)
    target = np.clip((e * D).sum(axis=2) / (dd + 1e-6), -0.5, 1.5)
    sl = (slice(None, None, STRIDE), slice(None, None, STRIDE))
    sw = dd[sl].ravel()
    return dict(X=X[sl].reshape(-1, len(FEATURES)), y=target[sl].ravel(),
                sw=sw / max(sw.sum(), 1e-6))  # each image carries equal total weight


def fit(name, train):
    model = MODELS[name]()
    X = np.concatenate([t["X"] for t in train])
    y = np.concatenate([t["y"] for t in train])
    sw = np.concatenate([t["sw"] for t in train])
    key = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
    model.fit(X, y, **{key: sw})
    return model


def predict_map(model, hazy, X):
    h, w = hazy.shape[:2]
    raw = np.clip(model.predict(X.reshape(-1, len(FEATURES))).reshape(h, w), 0, 1)
    gray = cv2.cvtColor(hazy, cv2.COLOR_RGB2GRAY)
    return np.clip(guided_filter(gray, raw.astype(np.float32), DCP["radius"], DCP["eps"]), 0, 1)


def evaluate(job):
    """Score one image for the given fitted models (dict name -> model)."""
    item, models, full = job
    hazy, restored, w_hand, X = compute(item)
    gt = load_rgb(item["gt"])
    gt_lab = rgb2lab(gt)
    row = dict(dataset=item["dataset"], category=item["category"], split=item["split"],
               image=Path(item["hazy"]).name)
    outputs = {}
    for name, model in models.items():
        w = predict_map(model, hazy, X)
        row[f"weight_mean_learned_{name}"] = float(w.mean())
        outputs[f"learned_{name}"] = blend(hazy, restored, w)
        outputs[f"matched_fixed_learned_{name}"] = blend(hazy, restored, w.mean())
    if full:
        outputs.update({"dcp": restored, "tuned_fixed": blend(hazy, restored, TUNED_ALPHA),
                        f"adaptive_{BASELINE_CFG}": blend(hazy, restored, w_hand),
                        f"matched_fixed_{BASELINE_CFG}": blend(hazy, restored, w_hand.mean())})
        for name in list(outputs):
            outputs[name + "+blue"], _ = correct_blue_tint(hazy, outputs[name], **BLUE)
    for name, img in outputs.items():
        for k, v in metrics(img, gt, gt_lab).items():
            row[f"{name}__{k}"] = v
    return row


def summarize(frame, groups):
    methods = sorted({c.split("__")[0] for c in frame.columns if "__" in c})
    rows = []
    for key, g in frame.groupby(groups):
        key = key if isinstance(key, tuple) else (key,)
        for m in methods:
            rows.append(dict(zip(groups, key), method=m, n=len(g),
                             psnr=g[f"{m}__psnr"].mean(), ssim=g[f"{m}__ssim"].mean(),
                             ciede=g[f"{m}__ciede"].mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    work = items()
    val = [it for it in work if it["split"] == "validation"]
    with ProcessPoolExecutor() as pool:
        train = list(pool.map(training_pixels, val))

    # 1. Model choice: 5-fold CV on validation, grouped by scene.
    folds = GroupKFold(n_splits=5).split(val, groups=[it["scene"] for it in val])
    cv_rows = []
    for k, (tr, te) in enumerate(folds):
        models = {n: fit(n, [train[i] for i in tr]) for n in MODELS}
        with ProcessPoolExecutor() as pool:
            for r in pool.map(evaluate, [(val[i], models, True) for i in te]):
                cv_rows.append(dict(r, fold=k))
        print("fold", k, "done", flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / "cv_per_image.csv", index=False)
    cv_summary = summarize(cv, ["dataset"])
    cv_summary.to_csv(OUT / "cv_summary.csv", index=False)
    cv_ssim = {n: float(cv[f"learned_{n}__ssim"].mean()) for n in MODELS}
    chosen = max(cv_ssim, key=cv_ssim.get)

    # 2. Refit on all validation images, evaluate test and RESIDE once.
    model = fit(chosen, train)
    rest = [it for it in work if it["split"] != "validation"]
    with ProcessPoolExecutor() as pool:
        final = pd.DataFrame(list(pool.map(evaluate, [(it, {chosen: model}, True)
                                                      for it in rest], chunksize=4)))
    final.to_csv(OUT / "per_image.csv", index=False)
    summary = summarize(final, ["dataset", "category", "split"])
    summary.to_csv(OUT / "summary.csv", index=False)

    diffs = []
    L, H = f"learned_{chosen}", f"adaptive_{BASELINE_CFG}"
    for (ds, cat, sp), g in final.groupby(["dataset", "category", "split"]):
        for label, a, b in (("learned - matched_fixed_learned", L, f"matched_fixed_{L}"),
                            ("learned - tuned_fixed", L, "tuned_fixed"),
                            ("learned - adaptive_hand", L, H),
                            ("learned+blue - tuned_fixed+blue", L + "+blue", "tuned_fixed+blue")):
            d = g[f"{a}__psnr"] - g[f"{b}__psnr"]
            diffs.append(dict(dataset=ds, category=cat, split=sp, comparison=label, n=len(g),
                              psnr_diff=d.mean(), psnr_diff_std=d.std(ddof=1),
                              psnr_win_rate=(d > 0).mean(),
                              ssim_diff=(g[f"{a}__ssim"] - g[f"{b}__ssim"]).mean(),
                              ciede_diff=(g[f"{a}__ciede"] - g[f"{b}__ciede"]).mean()))
    pd.DataFrame(diffs).to_csv(OUT / "paired_differences.csv", index=False)

    importance = {}
    if chosen == "trees":
        from sklearn.inspection import permutation_importance
        X = np.concatenate([t["X"] for t in train])
        y = np.concatenate([t["y"] for t in train])
        sw = np.concatenate([t["sw"] for t in train])
        idx = np.random.default_rng(0).choice(len(X), size=min(len(X), 50000), replace=False)
        imp = permutation_importance(model, X[idx], y[idx], sample_weight=sw[idx],
                                     n_repeats=5, random_state=0)
        importance = dict(zip(FEATURES, imp.importances_mean.round(5).tolist()))
    (OUT / "selection.json").write_text(json.dumps(dict(
        training_images="79 real-haze validation images", cv="5-fold GroupKFold by scene",
        criterion="mean SSIM", cv_ssim=cv_ssim, chosen_model=chosen, features=FEATURES,
        stride=STRIDE, permutation_importance=importance), indent=2) + "\n")

    pd.set_option("display.width", 250)
    print(json.dumps(dict(cv_ssim=cv_ssim, chosen=chosen, importance=importance), indent=2))
    print(cv_summary.round(3).to_string(index=False))
    print(summary[summary.method.isin([
        "dcp", "tuned_fixed", f"matched_fixed_{BASELINE_CFG}", H, f"matched_fixed_{L}", L,
        "tuned_fixed+blue", L + "+blue"])].round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
