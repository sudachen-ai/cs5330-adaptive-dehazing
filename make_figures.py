"""Qualitative figures for the report. Run after final_evaluation.py:
    python make_figures.py

For the NH-HAZE and O-HAZE test images and RESIDE outdoor it picks the image
where adaptive beats matched_fixed by the most (success) and by the least
(failure), using the weight-map configuration selected on validation.
Each figure row: hazy | ground truth | DCP | matched_fixed | adaptive |
adaptive+blue | weight map (black = 0, all original; white = 1, all DCP).
"""
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from dehaze import dcp, local_weights
from dehaze_with_blue_correction import correct_blue_tint
from final_evaluation import BLUE, DCP, OUT, ROOT, WEIGHT_CONFIGS, blend, load_rgb

FIGURES = Path("figures")
CASES = [("NH-HAZE", "outdoor", "test"), ("O-HAZE", "outdoor", "test"),
         ("RESIDE", "outdoor", "heldout")]
TILE_WIDTH = 260


def tile(image, label):
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    h, w = image.shape[:2]
    image = cv2.resize(image, (TILE_WIDTH, round(h * TILE_WIDTH / w)),
                       interpolation=cv2.INTER_AREA)
    bar = np.full((24, TILE_WIDTH, 3), 255, np.uint8)
    cv2.putText(bar, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                cv2.LINE_AA)
    return np.vstack([bar, np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)])


def row_for(dataset, category, name, cfg, scores):
    hazy_path = ROOT / dataset / "hazy" / category / name
    gt_path = ROOT / dataset / "GT" / category / name.replace("_hazy_", "_GT_", 1)
    hazy, gt = load_rgb(hazy_path), load_rgb(gt_path)
    restored, _, _ = dcp(hazy, **DCP)
    w, _, _ = local_weights(hazy, patch=DCP["patch"], radius=DCP["radius"], eps=DCP["eps"],
                            **WEIGHT_CONFIGS[cfg])
    adaptive = blend(hazy, restored, w)
    corrected, _ = correct_blue_tint(hazy, adaptive, **BLUE)
    panels = [(hazy, "hazy"), (gt, "ground truth"),
              (restored, f"DCP {scores['dcp']:.1f}"),
              (blend(hazy, restored, w.mean()), f"matched {scores['matched']:.1f}"),
              (adaptive, f"adaptive {scores['adaptive']:.1f}"),
              (corrected, f"adaptive+blue {scores['blue']:.1f}"),
              (w, "weight map")]
    return np.hstack([tile(img, label) for img, label in panels])


def main():
    FIGURES.mkdir(exist_ok=True)
    cfg = json.loads((OUT / "selection.json").read_text())["weight_config"]
    frame = pd.read_csv(OUT / "per_image.csv")
    frame["gain"] = frame[f"adaptive_{cfg}__psnr"] - frame[f"matched_fixed_{cfg}__psnr"]
    for dataset, category, split in CASES:
        sub = frame[(frame.dataset == dataset) & (frame.category == category)
                    & (frame.split == split)]
        rows = []
        for kind, pick in (("success", sub.loc[sub.gain.idxmax()]),
                           ("failure", sub.loc[sub.gain.idxmin()])):
            scores = dict(dcp=pick["dcp__psnr"], matched=pick[f"matched_fixed_{cfg}__psnr"],
                          adaptive=pick[f"adaptive_{cfg}__psnr"],
                          blue=pick[f"adaptive_{cfg}+blue__psnr"])
            body = row_for(dataset, category, pick.image, cfg, scores)
            head = np.full((26, body.shape[1], 3), 235, np.uint8)
            cv2.putText(head, f"{dataset} {category} {pick.image}  {kind}: adaptive - matched "
                        f"= {pick.gain:+.2f} dB (PSNR in dB under each panel)", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(np.vstack([head, body]))
        width = max(r.shape[1] for r in rows)
        board = np.vstack([np.pad(r, ((0, 6), (0, width - r.shape[1]), (0, 0)),
                                  constant_values=255) for r in rows])
        out = FIGURES / f"{dataset.lower()}_{category}_success_failure.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(board, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("wrote", out)


if __name__ == "__main__":
    main()
