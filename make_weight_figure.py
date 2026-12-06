"""Weight maps side by side: hand-made, learned and oracle. Run after
learned_weight.py:
    python make_weight_figure.py

Rows: the NH-HAZE and O-HAZE test images where the learned map gains the most
over the hand-made one, and the RESIDE outdoor image where the hand-made map
loses the most. Weight maps: black = 0 (all original), white = 1 (all DCP).
The oracle weight uses the ground truth and is shown for diagnosis only.
"""
import json

import cv2
import numpy as np
import pandas as pd

from analyze_reside_failure import oracle_weight
from final_evaluation import load_rgb
from learned_weight import OUT, compute, fit, items, predict_map, training_pixels
from make_figures import FIGURES, tile


def main():
    chosen = json.loads((OUT / "selection.json").read_text())["chosen_model"]
    work = items()
    model = fit(chosen, [training_pixels(it) for it in work if it["split"] == "validation"])
    frame = pd.read_csv(OUT / "per_image.csv")
    L = f"learned_{chosen}"
    frame["gain_vs_hand"] = frame[f"{L}__psnr"] - frame["adaptive_b3__psnr"]
    frame["hand_vs_matched"] = frame["adaptive_b3__psnr"] - frame["matched_fixed_b3__psnr"]
    picks = []
    for ds in ("NH-HAZE", "O-HAZE"):
        sub = frame[(frame.dataset == ds) & (frame.split == "test")]
        picks.append(sub.loc[sub.gain_vs_hand.idxmax()])
    sub = frame[(frame.dataset == "RESIDE") & (frame.category == "outdoor")]
    picks.append(sub.loc[sub.hand_vs_matched.idxmin()])
    by_name = {(it["dataset"], it["category"], it["hazy"].rsplit("/", 1)[-1]): it for it in work}
    rows = []
    for p in picks:
        it = by_name[(p.dataset, p.category, p.image)]
        hazy, restored, w_hand, X = compute(it)
        gt = load_rgb(it["gt"])
        w_learned = predict_map(model, hazy, X)
        panels = [(hazy, "hazy"), (gt, "ground truth"),
                  (w_hand, f"hand-made weight ({p['adaptive_b3__psnr']:.1f} dB)"),
                  (w_learned, f"learned weight ({p[L + '__psnr']:.1f} dB)"),
                  (oracle_weight(hazy, restored, gt), "oracle weight (uses GT)")]
        body = np.hstack([tile(img, label) for img, label in panels])
        head = np.full((26, body.shape[1], 3), 235, np.uint8)
        cv2.putText(head, f"{p.dataset} {p.category} {p.image}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.vstack([head, body]))
    width = max(r.shape[1] for r in rows)
    board = np.vstack([np.pad(r, ((0, 6), (0, width - r.shape[1]), (0, 0)),
                              constant_values=255) for r in rows])
    out = FIGURES / "weight_maps_hand_learned_oracle.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(board, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out)


if __name__ == "__main__":
    main()
