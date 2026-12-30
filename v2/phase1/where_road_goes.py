"""
Phase 1 (RoadSense V2): which class do the true road pixels get when SegFormer misses them?

run_phase1.py only says road / sidewalk / terrain / other. This script splits
"other" into the Cityscapes classes (building, wall, person, vegetation, car...),
for the two zero-shot models. The fine-tuned model has only 2 classes, so it is skipped.
Same images, same input size and same cue images as run_phase1.py.

Outputs (in --out), existing Phase 1 files are not touched:
    road_pixels_per_image.csv  image x model x cue x class: number of true road pixels
    road_pixels_summary.csv    model x surface x cue: share of true road pixels per class

Run from the RoadSense folder:
    python v2/phase1/where_road_goes.py --limit 3      (quick test, one image per surface)
    python v2/phase1/where_road_goes.py
Add the texture-only images (slower):
    python v2/phase1/where_road_goes.py --cues original shape texture
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cues import make_shape, make_texture
from run_phase1 import load_models, predict_classes


def run(args):
    data = Path(args.data)
    index = pd.read_csv(data / "index.csv", dtype={"id": str})
    test = index[(index.split == "test") & (index.exclude_from_eval == 0)]
    if args.limit:
        test = test.groupby("surface").head(1).head(args.limit)
    test = test.reset_index(drop=True)

    models = load_models(None)                    # None: zero-shot models only
    rows, t0 = [], time.time()
    for n, r in test.iterrows():
        img = cv2.imread(str(data / r["file"]))
        gt = cv2.imread(str(data / r["mask"]), cv2.IMREAD_GRAYSCALE)

        versions = []
        if "original" in args.cues:
            versions.append(("original", 0, img, gt))
        if "shape" in args.cues:
            versions.append(("shape", 0, make_shape(img), gt))
        if "texture" in args.cues:
            for seed in range(3):                 # same 3 shuffles as run_phase1.py
                versions.append(("texture", seed, *make_texture(img, gt, 32, seed=seed)))

        for cue, seed, v_img, v_gt in versions:
            for name, (model, _, names) in models.items():
                went = predict_classes(model, v_img, args.size)[v_gt == 1]
                counts = np.bincount(went, minlength=len(names))
                for cls_name, k in names.items():
                    rows.append({"id": r["id"], "surface": r["surface"], "model": name, "cue": cue,
                                 "seed": seed, "class": cls_name, "pixels": int(counts[k])})
        print(f"[{n + 1}/{len(test)}] {r['id']} {r['surface']}  ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def summarize(df):
    """Share of the true road pixels per class, pooled over images (each row sums to 1)."""
    table = df.pivot_table(index=["model", "surface", "cue"], columns="class",
                           values="pixels", aggfunc="sum")
    share = table.div(table.sum(axis=1), axis=0)
    return share[share.mean().sort_values(ascending=False).index]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder that contains index.csv")
    ap.add_argument("--size", type=int, nargs=2, default=[768, 432], metavar=("H", "W"))
    ap.add_argument("--cues", nargs="+", default=["original", "shape"],
                    choices=["original", "shape", "texture"])
    ap.add_argument("--limit", type=int, default=0, help="quick test: one image per surface, at most N")
    ap.add_argument("--out", default="v2/phase1/results")
    args = ap.parse_args()

    out = Path(args.out + "_test" if args.limit else args.out)   # a test never overwrites the real run
    out.mkdir(parents=True, exist_ok=True)
    df = run(args)
    df.to_csv(out / "road_pixels_per_image.csv", index=False)
    summary = summarize(df)
    summary.round(4).to_csv(out / "road_pixels_summary.csv")

    for key, row in summary.iterrows():
        top = row.drop("road").nlargest(3)
        print(f"{' | '.join(key):45s} road {row['road']:.0%}  missed as: "
              + ", ".join(f"{c} {v:.1%}" for c, v in top.items()))
    print("saved in", out)


if __name__ == "__main__":
    main()
