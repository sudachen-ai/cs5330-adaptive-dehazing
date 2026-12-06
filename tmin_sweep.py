"""t_min sweep. Run from the repository root:
    python tmin_sweep.py [--out DIR] [--step N]

Same settings as analyze_reside_failure.py (brightness 3.0, omega 0.90); only
t_min changes. The weight map does not depend on t_min, so every change comes
from the DCP output. Per image and t_min: PSNR/SSIM of dcp, matched_fixed and
adaptive, the exact gap decomposition, and the oracle weight in bright-flat
regions (sky / white walls).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from dehaze import process
from analyze_reside_failure import COMMON, SETS, load_rgb, oracle_weight, pairs, psnr

T_MINS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]


def ssim(a, b):
    return float(structural_similarity(a, b, data_range=1.0, channel_axis=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("evaluation_results/tmin_sweep"))
    ap.add_argument("--step", type=int, default=1, help="use every Nth image")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in COMMON.items() if k != "t_min"}
    rows = []
    for dataset, category, tag in SETS:
        for i, (hp, gp) in enumerate(pairs(dataset, category, tag)):
            if i % args.step:
                continue
            hazy, gt = load_rgb(hp), load_rgb(gp)
            for t_min in T_MINS:
                res = process(hazy, t_min=t_min, brightness_coef=3.0, **base)
                w = res["weights"]
                d = (w - w.mean())[..., None]
                D = res["dcp"] - hazy
                r = res["matched_fixed"] - gt
                w_star = oracle_weight(hazy, res["dcp"], gt)
                oracle = (1 - w_star[..., None]) * hazy + w_star[..., None] * res["dcp"]
                bf = (res["brightness"] > 0.7) & (res["gradient"] < 0.08)
                row = dict(dataset=dataset, category=category, image=hp.name, t_min=t_min,
                           frac_at_floor=float((res["transmission"] <= t_min + 1e-6).mean()),
                           align=float(2 * np.mean(d * r * D)),
                           penalty=float(np.mean(d * d * D * D)),
                           corr_w_oracle=float(np.corrcoef(w.ravel(), w_star.ravel())[0, 1]),
                           w_star_bf=float(w_star[bf].mean()) if bf.any() else np.nan,
                           psnr_oracle=psnr(float(np.mean((oracle - gt) ** 2))))
                for m in ("dcp", "matched_fixed", "adaptive"):
                    row[f"psnr_{m}"] = psnr(float(np.mean((res[m] - gt) ** 2)))
                    row[f"ssim_{m}"] = ssim(gt, res[m])
                rows.append(row)
        print("done", dataset, category, flush=True)
    f = pd.DataFrame(rows)
    f["gain"] = f.psnr_adaptive - f.psnr_matched_fixed
    f["win"] = f.gain > 0
    f.to_csv(args.out / "per_image.csv", index=False)
    agg = f.groupby(["dataset", "category", "t_min"]).agg(
        n=("image", "size"), at_floor=("frac_at_floor", "mean"),
        dcp=("psnr_dcp", "mean"), matched=("psnr_matched_fixed", "mean"),
        adaptive=("psnr_adaptive", "mean"), gain=("gain", "mean"), win=("win", "mean"),
        ssim_dcp=("ssim_dcp", "mean"), ssim_adaptive=("ssim_adaptive", "mean"),
        align=("align", "mean"), penalty=("penalty", "mean"),
        corr=("corr_w_oracle", "mean"), w_star_bf=("w_star_bf", "mean"),
    ).reset_index()
    agg.to_csv(args.out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
