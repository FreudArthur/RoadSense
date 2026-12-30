"""
Phase 1 (RoadSense V2): does SegFormer find the road from its shape or from its texture?

For every test image (exclude_from_eval == 0) and every model, the road IoU is
measured on three versions of the image:
    original | shape-only | texture-only      (see cues.py)

All models run at the SAME input size (rule of the V2 spec). Phase 2 will vary it.

Outputs (in --out):
    per_image.csv  one row per image x model x cue: inter, union, and where the
                   true road pixels went (road / sidewalk / terrain / other)
    summary.csv    pooled IoU per model x surface: Q_O, Q_S, Q_T, S_cd, R_cd

Metrics (Heinert et al. 2025):
    Q_O, Q_S, Q_T  pooled road IoU on original, shape-only, texture-only
    S_cd = (Q_S/s) / (Q_S/s + Q_T/t)   > 0.5 means the model leans on shape
           s, t = mean of Q_S, Q_T over all models, on ALL test images
           (the same s, t for every surface, so surfaces can be compared)
    R_cd = (Q_S + Q_T) / (2 Q_O)       how much is kept once a cue is removed

Run from the RoadSense folder (CPU works, about 15 to 30 min):
    python v2/phase1/run_phase1.py
Quick test on 3 images first:
    python v2/phase1/run_phase1.py --limit 3
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from cues import make_shape, make_texture

MEAN = np.array([0.485, 0.456, 0.406]) * 255
STD = np.array([0.229, 0.224, 0.225]) * 255
B0_CITY = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
B2_CITY = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- models ----------

def load_models(ft_weights):
    """name -> (model, road class id, {class name: id} for zero-shot models)."""
    models = {}
    for name, hf in [("b0_zero_shot", B0_CITY), ("b2_zero_shot", B2_CITY)]:
        m = SegformerForSemanticSegmentation.from_pretrained(hf).to(DEVICE).eval()
        ids = {v: k for k, v in m.config.id2label.items()}
        models[name] = (m, ids["road"], ids)
    if ft_weights and Path(ft_weights).exists():
        m = SegformerForSemanticSegmentation.from_pretrained(B0_CITY, num_labels=2, ignore_mismatched_sizes=True)
        m.load_state_dict(torch.load(ft_weights, map_location=DEVICE))
        models["b0_finetuned"] = (m.to(DEVICE).eval(), 1, None)
    else:
        print(f"! fine-tuned weights not found ({ft_weights}), skipping that model")
    return models


@torch.no_grad()
def predict_classes(model, img_bgr, size):
    """Class id of every pixel, at the image's full resolution. size = (height, width)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE)
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits, size=img_bgr.shape[:2], mode="bilinear", align_corners=False)
    return logits[0].argmax(0).cpu().numpy()


def score(cls, gt, road_id, names):
    """Intersection, union, and where the true road pixels went."""
    pred = cls == road_id
    truth = gt == 1
    row = {"inter": int((pred & truth).sum()), "union": int((pred | truth).sum())}
    if names is not None:                         # zero-shot: Cityscapes classes
        went = cls[truth]
        n = max(len(went), 1)
        for c in ["road", "sidewalk", "terrain"]:
            row[f"to_{c}"] = float((went == names[c]).sum()) / n
        row["to_other"] = 1 - row["to_road"] - row["to_sidewalk"] - row["to_terrain"]
    return row


# ---------- main loop ----------

def run(args):
    data = Path(args.data)
    index = pd.read_csv(data / "index.csv", dtype={"id": str})
    test = index[(index.split == "test") & (index.exclude_from_eval == 0)].reset_index(drop=True)
    if args.limit:
        test = test.groupby("surface").head(1).head(args.limit)
    print(f"{len(test)} test images, input size {args.size}, device {DEVICE}")

    models = load_models(args.ft_weights)
    rows, t0 = [], time.time()
    for n, r in test.iterrows():
        img = cv2.imread(str(data / r["file"]))
        gt = cv2.imread(str(data / r["mask"]), cv2.IMREAD_GRAYSCALE)

        versions = [("original", img, gt, 0), ("shape", make_shape(img, args.shape_method), gt, 0)]
        for seed in range(args.seeds):            # several shuffles, pooled later
            t_img, t_gt = make_texture(img, gt, args.cells, seed=seed)
            versions.append(("texture", t_img, t_gt, seed))

        for cue, v_img, v_gt, seed in versions:
            for name, (model, road_id, names) in models.items():
                cls = predict_classes(model, v_img, args.size)
                rows.append({"id": r["id"], "surface": r["surface"], "model": name,
                             "cue": cue, "seed": seed, **score(cls, v_gt, road_id, names)})
        print(f"[{n + 1}/{len(test)}] {r['id']} {r['surface']}  ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def pooled_iou(df):
    return df.inter.sum() / max(df.union.sum(), 1)


def summarize(per_image):
    q = (per_image.groupby(["model", "surface", "cue"])
         .apply(pooled_iou, include_groups=False).unstack("cue"))
    q_all = (per_image.groupby(["model", "cue"])
             .apply(pooled_iou, include_groups=False).unstack("cue"))
    q_all.index = pd.MultiIndex.from_product([q_all.index, ["ALL"]], names=["model", "surface"])
    q = pd.concat([q, q_all]).rename(columns={"original": "Q_O", "shape": "Q_S", "texture": "Q_T"})

    s = q.xs("ALL", level="surface").Q_S.mean()   # normalisation over the model set
    t = q.xs("ALL", level="surface").Q_T.mean()
    q["S_cd"] = (q.Q_S / s) / (q.Q_S / s + q.Q_T / t)
    q["R_cd"] = (q.Q_S + q.Q_T) / (2 * q.Q_O)
    q["n_images"] = per_image[per_image.cue == "original"].groupby(["model", "surface"]).size()
    q.loc[(slice(None), "ALL"), "n_images"] = per_image[per_image.cue == "original"].groupby("model").size().values
    q["n_images"] = q.n_images.astype(int)
    return q.sort_index().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder that contains index.csv")
    ap.add_argument("--ft-weights", default="results/segformer_b0_roadsense_train59.pt")
    ap.add_argument("--size", type=int, nargs=2, default=[768, 432], metavar=("H", "W"),
                    help="input size for ALL models (default = fine-tuning size)")
    ap.add_argument("--cells", type=int, default=32, help="Voronoi cells (paper: 32)")
    ap.add_argument("--seeds", type=int, default=3, help="texture shuffles per image")
    ap.add_argument("--shape-method", default="epf", choices=["epf", "bilateral"])
    ap.add_argument("--limit", type=int, default=0, help="quick test: one image per surface, at most N")
    ap.add_argument("--out", default="v2/phase1/results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_image = run(args)
    per_image.to_csv(out / "per_image.csv", index=False)
    summary = summarize(per_image)
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 140, "display.max_rows", 100):
        print(summary)
    print("saved", out / "per_image.csv", "and", out / "summary.csv")


if __name__ == "__main__":
    main()
