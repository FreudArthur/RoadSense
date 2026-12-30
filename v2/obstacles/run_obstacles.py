"""
Obstacles (RoadSense V2): does an object on the road change what SegFormer calls "road"?

Same idea as roadsense_obstacles.ipynb, but on every test image and with ground truth.
On each image, a box is pasted at the most interior point of the true road, in several sizes:
    gray     gray box (close to the colour of asphalt)
    red      red box (stands out from any road)
    control  same shape, filled with road taken elsewhere in the image

Outputs (in --out):
    per_image.csv  one row per image x model x kind x size (pixel counts), written after
                   each image: if the run is interrupted, start it again and it continues
    summary.csv    pooled over images, per model x surface x kind x size:
        obst_as_road  share of the pasted box predicted as road (0 is best for gray and red,
                      1 is expected for control, which really is road)
        lost_out      share of the baseline road, outside the box, that is no longer road
        gained_out    new road pixels outside the box, relative to the baseline road

Run from the RoadSense folder:
    python v2/obstacles/run_obstacles.py --limit 2 --out v2/obstacles/results_test
    python v2/obstacles/run_obstacles.py
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from run_phase1 import load_models, predict_classes

COLORS = {"gray": (110, 110, 110), "red": (40, 40, 200)}   # BGR
KEYS = ["model", "surface", "kind", "size"]


def box_at(cx, cy, height_px):
    """(x0, y0, x1, y1) of a 4:3 box centred on (cx, cy)."""
    w, h = int(height_px * 4 / 3), int(height_px)
    x0, y0 = cx - w // 2, cy - h // 2
    return x0, y0, x0 + w, y0 + h


def road_centre(gt):
    """Road pixel that is farthest from the road border and from the image border."""
    padded = np.pad((gt == 1).astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    cy, cx = np.unravel_index(dist.argmax(), dist.shape)
    return int(cx), int(cy)


def fits(gt, box):
    x0, y0, x1, y1 = box
    return (x0 >= 0 and y0 >= 0 and x1 <= gt.shape[1] and y1 <= gt.shape[0]
            and bool((gt[y0:y1, x0:x1] == 1).all()))


def control_source(gt, box):
    """Box of the same size, fully on the road and not overlapping `box`, or None."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    total = cv2.integral((gt == 1).astype(np.uint8))
    inside = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
    ys, xs = np.nonzero(inside == w * h)          # top-left corners of valid boxes
    apart = (np.abs(xs - x0) >= w) | (np.abs(ys - y0) >= h)
    xs, ys = xs[apart], ys[apart]
    if len(xs) == 0:
        return None
    k = ((xs - x0) ** 2 + (ys - y0) ** 2).argmin()  # closest one: similar scale and light
    return xs[k], ys[k], xs[k] + w, ys[k] + h


def paste(img, box, kind, gt):
    x0, y0, x1, y1 = box
    out = img.copy()
    if kind == "control":
        src = control_source(gt, box)
        if src is None:
            return None
        sx0, sy0, sx1, sy1 = src
        out[y0:y1, x0:x1] = img[sy0:sy1, sx0:sx1]
    else:
        out[y0:y1, x0:x1] = COLORS[kind]
    return out


def run_image(r, data, models, args):
    img = cv2.imread(str(data / r["file"]))
    gt = cv2.imread(str(data / r["mask"]), cv2.IMREAD_GRAYSCALE)
    centre = road_centre(gt)
    base = {n: predict_classes(m, img, args.input_size) == road for n, (m, road, _) in models.items()}

    rows = []
    for size in args.sizes:
        box = box_at(*centre, size * img.shape[0])
        if not fits(gt, box):
            continue
        obst = np.zeros(gt.shape, bool)
        obst[box[1]:box[3], box[0]:box[2]] = True
        for kind in ["gray", "red", "control"]:
            new_img = paste(img, box, kind, gt)
            if new_img is None:
                continue
            for name, (model, road, _) in models.items():
                pred = predict_classes(model, new_img, args.input_size) == road
                before = base[name]
                rows.append({"id": r["id"], "surface": r["surface"], "model": name, "kind": kind, "size": size,
                             "obst": int(obst.sum()), "obst_road": int((pred & obst).sum()),
                             "obst_road_before": int((before & obst).sum()),
                             "base_out": int((before & ~obst).sum()),
                             "lost": int((before & ~pred & ~obst).sum()),
                             "gained": int((~before & pred & ~obst).sum())})
    return rows


def summarize(df):
    df = pd.concat([df, df.assign(surface="ALL")])
    g = df.groupby(KEYS)
    s = g[["obst", "obst_road", "obst_road_before", "base_out", "lost", "gained"]].sum()
    return pd.DataFrame({"obst_as_road": s.obst_road / s.obst,
                         "before": s.obst_road_before / s.obst,
                         "lost_out": s.lost / s.base_out,
                         "gained_out": s.gained / s.base_out,
                         "n_images": g.size()}).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder that contains index.csv")
    ap.add_argument("--ft-weights", default="results/segformer_b0_roadsense_train59.pt")
    ap.add_argument("--models", nargs="+", default=["b0_zero_shot", "b0_finetuned"],
                    help="b2_zero_shot also works, but is slower")
    ap.add_argument("--input-size", type=int, nargs=2, default=[768, 432], metavar=("H", "W"))
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.04, 0.08, 0.12, 0.20],
                    help="box height, as a fraction of the image height")
    ap.add_argument("--limit", type=int, default=0, help="quick test: first N images")
    ap.add_argument("--out", default="v2/obstacles/results")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(data / "index.csv", dtype={"id": str})
    test = index[(index.split == "test") & (index.exclude_from_eval == 0)].reset_index(drop=True)
    if args.limit:
        test = test.head(args.limit)

    csv = out / "per_image.csv"
    done = set(pd.read_csv(csv, dtype={"id": str}).id) if csv.exists() else set()
    print(f"{len(test)} test images, {len(done)} already done")

    models = {n: m for n, m in load_models(args.ft_weights).items() if n in args.models}
    t0 = time.time()
    for n, r in test.iterrows():
        if r["id"] in done:
            continue
        rows = run_image(r, data, models, args)
        if rows:
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        print(f"[{n + 1}/{len(test)}] {r['id']} {r['surface']}  {len(rows)} rows  ({time.time() - t0:.0f} s)")

    summary = summarize(pd.read_csv(csv, dtype={"id": str}))
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(summary.xs("ALL", level="surface"))
    print("saved", csv, "and", out / "summary.csv")


if __name__ == "__main__":
    main()
