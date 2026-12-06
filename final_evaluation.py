"""Final evaluation with a validation/test split.

Run from the repository root (about 10 minutes on an 8-core laptop):
    python final_evaluation.py

Protocol
- NH-HAZE and O-HAZE are split by scene into validation (79 images) and test
  (20 images): splits/real_haze/validation.csv and test.csv.
- Every choice is made on the validation images only, with mean SSIM as the
  criterion (PSNR is reported alongside):
    * the single blend weight for `tuned_fixed`;
    * which weight-map coefficients to use for `adaptive`.
- The test images and RESIDE are then evaluated once with those choices.
  RESIDE was never used to choose anything.

Methods (all use the same DCP output: patch 15, omega 0.90, t_min 0.1)
- original, dcp
- tuned_fixed: one weight for every pixel and image, chosen on validation
- matched_fixed_<cfg>: one weight per image = mean of that image's weight map
- adaptive_<cfg>: per-pixel weight map
- <method>+blue: the blue-tint correction from dehaze_with_blue_correction.py
  applied to that method's output (final settings from
  evaluate_dehazing_blue_adjustment.py).

Metrics: PSNR (dB), SSIM, and mean CIEDE2000 color difference (lower is better).
Outputs go to evaluation_results/final/.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

from dehaze import dcp, local_weights
from dehaze_with_blue_correction import correct_blue_tint

ROOT = Path("datasets/datasets_quarter_size")
SPLITS = Path("splits/real_haze")
OUT = Path("evaluation_results/final")

DCP = dict(patch=15, omega=0.90, t_min=0.1, radius=20, eps=1e-3)
# Weight-map coefficient sets that were proposed during the project.
WEIGHT_CONFIGS = {
    "initial": dict(brightness_coef=1.5, saturation_coef=-1.0, contrast_coef=-1.0,
                    gradient_coef=-0.5, bias=-0.5, k=1.0),
    "b3": dict(brightness_coef=3.0, saturation_coef=-1.0, contrast_coef=-1.0,
               gradient_coef=-0.5, bias=-0.5, k=1.0),
    "tuned": dict(brightness_coef=5.0, saturation_coef=-1.0, contrast_coef=-4.0,
                  gradient_coef=-2.0, bias=-1.0, k=1.0),
}
BLUE = dict(brightness_threshold=0.0, saturation_threshold=1, blue_threshold=0.0,
            strength=1.0, radius=30)
ALPHAS = np.round(np.linspace(0, 1, 11), 2)


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def items():
    rows = []
    for split, name in (("validation", "validation.csv"), ("test", "test.csv")):
        for r in pd.read_csv(SPLITS / name).itertuples():
            rows.append(dict(dataset=r.dataset, category=r.category, split=split,
                             hazy=str(ROOT / r.hazy_path), gt=str(ROOT / r.gt_path)))
    for category in ("indoor", "outdoor"):
        for hp in sorted((ROOT / "RESIDE" / "hazy" / category).glob("*.jpg")):
            gp = ROOT / "RESIDE" / "GT" / category / hp.name.replace("_hazy_", "_GT_", 1)
            rows.append(dict(dataset="RESIDE", category=category, split="heldout",
                             hazy=str(hp), gt=str(gp)))
    return rows


def metrics(img, gt, gt_lab):
    img = np.clip(img, 0, 1).astype(np.float32)
    mse = float(np.mean((img - gt) ** 2))
    return dict(psnr=10 * np.log10(1.0 / max(mse, 1e-12)),
                ssim=float(structural_similarity(gt, img, data_range=1.0, channel_axis=2)),
                ciede=float(np.mean(deltaE_ciede2000(gt_lab, rgb2lab(img)))))


def blend(hazy, restored, w):
    w = np.asarray(w, np.float32)
    if w.ndim == 2:
        w = w[..., None]
    return (1 - w) * hazy + w * restored


def evaluate_image(item):
    hazy, gt = load_rgb(item["hazy"]), load_rgb(item["gt"])
    gt_lab = rgb2lab(gt)
    restored, _, _ = dcp(hazy, **DCP)
    out = {"original": hazy, "dcp": restored}
    weight_means = {}
    for name, cfg in WEIGHT_CONFIGS.items():
        w, _, _ = local_weights(hazy, patch=DCP["patch"], radius=DCP["radius"],
                                eps=DCP["eps"], **cfg)
        weight_means[name] = float(w.mean())
        out[f"adaptive_{name}"] = blend(hazy, restored, w)
        out[f"matched_fixed_{name}"] = blend(hazy, restored, w.mean())
    row = dict(dataset=item["dataset"], category=item["category"], split=item["split"],
               image=Path(item["hazy"]).name,
               **{f"weight_mean_{k}": v for k, v in weight_means.items()})
    for method, img in out.items():
        for k, v in metrics(img, gt, gt_lab).items():
            row[f"{method}__{k}"] = v
    for method in ["dcp"] + [f"{p}_{n}" for n in WEIGHT_CONFIGS
                             for p in ("matched_fixed", "adaptive")]:
        corrected, _ = correct_blue_tint(hazy, out[method], **BLUE)
        for k, v in metrics(corrected, gt, gt_lab).items():
            row[f"{method}+blue__{k}"] = v
    # Fixed-weight curve, used to pick tuned_fixed on validation images.
    for a in ALPHAS:
        img = blend(hazy, restored, a)
        for k, v in metrics(img, gt, gt_lab).items():
            row[f"alpha_{a:.1f}__{k}"] = v
        corrected, _ = correct_blue_tint(hazy, img, **BLUE)
        for k, v in metrics(corrected, gt, gt_lab).items():
            row[f"alpha_{a:.1f}+blue__{k}"] = v
    return row


def methods_in(frame):
    return sorted({c.split("__")[0] for c in frame.columns if "__" in c})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    work = items()
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(evaluate_image, work, chunksize=4))
    frame = pd.DataFrame(rows)
    val = frame[frame.split == "validation"]

    # 1. Choose the fixed weight on validation (mean SSIM).
    alpha_ssim = {a: val[f"alpha_{a:.1f}__ssim"].mean() for a in ALPHAS}
    best_alpha = max(alpha_ssim, key=alpha_ssim.get)
    for suffix in ("", "+blue"):
        for k in ("psnr", "ssim", "ciede"):
            frame[f"tuned_fixed{suffix}__{k}"] = frame[f"alpha_{best_alpha:.1f}{suffix}__{k}"]
    # 2. Choose the weight-map coefficients on validation (mean SSIM of adaptive).
    cfg_ssim = {n: val[f"adaptive_{n}__ssim"].mean() for n in WEIGHT_CONFIGS}
    best_cfg = max(cfg_ssim, key=cfg_ssim.get)

    frame = frame.drop(columns=[c for c in frame.columns if c.startswith("alpha_")])
    frame.to_csv(OUT / "per_image.csv", index=False)

    groups = ["dataset", "category", "split"]
    long = []
    for (ds, cat, sp), g in frame.groupby(groups):
        for m in methods_in(frame):
            long.append(dict(dataset=ds, category=cat, split=sp, method=m, n=len(g),
                             psnr=g[f"{m}__psnr"].mean(), ssim=g[f"{m}__ssim"].mean(),
                             ciede=g[f"{m}__ciede"].mean()))
    summary = pd.DataFrame(long)
    summary.to_csv(OUT / "summary_all_methods.csv", index=False)

    # Paired differences that answer the two project questions.
    diffs = []
    for (ds, cat, sp), g in frame.groupby(groups):
        for label, a, b in (
                ("adaptive - matched_fixed", f"adaptive_{best_cfg}", f"matched_fixed_{best_cfg}"),
                ("adaptive+blue - matched_fixed+blue", f"adaptive_{best_cfg}+blue",
                 f"matched_fixed_{best_cfg}+blue"),
                ("adaptive - tuned_fixed", f"adaptive_{best_cfg}", "tuned_fixed"),
                ("matched_fixed+blue - matched_fixed", f"matched_fixed_{best_cfg}+blue",
                 f"matched_fixed_{best_cfg}"),
                ("dcp+blue - dcp", "dcp+blue", "dcp")):
            d_psnr = g[f"{a}__psnr"] - g[f"{b}__psnr"]
            d_ssim = g[f"{a}__ssim"] - g[f"{b}__ssim"]
            diffs.append(dict(dataset=ds, category=cat, split=sp, comparison=label, n=len(g),
                              psnr_diff=d_psnr.mean(), psnr_diff_std=d_psnr.std(ddof=1),
                              psnr_win_rate=(d_psnr > 0).mean(),
                              ssim_diff=d_ssim.mean(), ssim_win_rate=(d_ssim > 0).mean(),
                              ciede_diff=(g[f"{a}__ciede"] - g[f"{b}__ciede"]).mean()))
    pd.DataFrame(diffs).to_csv(OUT / "paired_differences.csv", index=False)

    # Compact headline table for the report.
    keep = ["original", "dcp", "tuned_fixed", f"matched_fixed_{best_cfg}",
            f"adaptive_{best_cfg}", "tuned_fixed+blue", f"matched_fixed_{best_cfg}+blue",
            f"adaptive_{best_cfg}+blue"]
    head = summary[summary.method.isin(keep) & (summary.split != "validation")].copy()
    head["method"] = pd.Categorical(head.method, keep, ordered=True)
    head = head.sort_values(["dataset", "category", "method"])
    head.to_csv(OUT / "headline.csv", index=False)

    selection = dict(criterion="mean SSIM on the 79 validation images",
                     tuned_fixed_alpha=float(best_alpha),
                     alpha_validation_ssim={f"{a:.1f}": v for a, v in alpha_ssim.items()},
                     weight_config=best_cfg, weight_config_validation_ssim=cfg_ssim)
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    (OUT / "config.json").write_text(json.dumps(
        dict(dcp=DCP, weight_configs=WEIGHT_CONFIGS, blue_correction=BLUE,
             alphas=ALPHAS.tolist(), resolution="quarter"), indent=2) + "\n")

    pd.set_option("display.width", 250)
    print(json.dumps(selection, indent=2))
    print(head.round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
