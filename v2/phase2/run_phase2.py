"""
Phase 2 (RoadSense V2): how does the road IoU change with the input size?

Every model sees every original test image at several input sizes. The prediction
is always brought back to the full image size before the IoU is computed, so
only the size seen by the model changes.

Two sweeps (--sweep):
    scale   same proportions, 5 sizes: does the scale of the texture matter? (H2)
    aspect  height or width changed alone: is it the scale, or the deformation?

Outputs (in --out), one pair per sweep:
    <sweep>_per_image.csv  image x model x size: inter, union, and the share of
                           the image predicted as road
    <sweep>_summary.csv    pooled road IoU per model x surface (rows) x size (columns)

The per-image file is saved after each image. If the run stops, launch the same
command again: finished images are skipped.

Run from the RoadSense folder:
    python v2/phase2/run_phase2.py --limit 3      (quick test, one image per surface)
    python v2/phase2/run_phase2.py
    python v2/phase2/run_phase2.py --sweep aspect
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from run_phase1 import load_models, pooled_iou, predict_classes  # noqa: E402

# (height, width). 768x432 is the fine-tuning size and belongs to both sweeps.
SWEEPS = {
    "scale": [(384, 216), (768, 432), (1152, 648), (1536, 864), (1920, 1080)],
    "aspect": [(768, 432), (1536, 432), (768, 864)],
}


def run(args, sizes, csv_path):
    data = Path(args.data)
    index = pd.read_csv(data / "index.csv", dtype={"id": str})
    test = index[(index.split == "test") & (index.exclude_from_eval == 0)]
    if args.limit:
        test = test.groupby("surface").head(1).head(args.limit)

    df = pd.read_csv(csv_path, dtype={"id": str}) if csv_path.exists() else pd.DataFrame()
    done = set(df["id"]) if len(df) else set()
    todo = test[~test["id"].isin(done)]
    print(f"{len(test)} test images, {len(test) - len(todo)} already done, sizes {sizes}")
    if todo.empty:
        return df

    models = load_models(args.ft_weights)
    t0 = time.time()
    for n, (_, r) in enumerate(todo.iterrows(), start=1):
        img = cv2.imread(str(data / r["file"]))
        truth = cv2.imread(str(data / r["mask"]), cv2.IMREAD_GRAYSCALE) == 1
        rows = []
        for h, w in sizes:
            for name, (model, road_id, _) in models.items():
                pred = predict_classes(model, img, (h, w)) == road_id
                rows.append({"id": r["id"], "surface": r["surface"], "model": name, "size": f"{h}x{w}",
                             "inter": int((pred & truth).sum()), "union": int((pred | truth).sum()),
                             "road_share": round(float(pred.mean()), 4)})
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        df.to_csv(csv_path, index=False)
        print(f"[{n}/{len(todo)}] {r['id']} {r['surface']}  ({time.time() - t0:.0f} s)")
    return df


def summarize(df, sizes):
    per_surface = df.groupby(["model", "surface", "size"])[["inter", "union"]].apply(pooled_iou)
    everything = (df.assign(surface="ALL").groupby(["model", "surface", "size"])[["inter", "union"]]
                  .apply(pooled_iou))
    table = pd.concat([per_surface, everything]).unstack("size")[[f"{h}x{w}" for h, w in sizes]]
    table["best_size"] = table.idxmax(axis=1)
    table["n_images"] = pd.concat([df, df.assign(surface="ALL")]).groupby(["model", "surface"])["id"].nunique()
    return table.sort_index().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder that contains index.csv")
    ap.add_argument("--ft-weights", default="results/segformer_b0_roadsense_train59.pt")
    ap.add_argument("--sweep", default="scale", choices=list(SWEEPS))
    ap.add_argument("--limit", type=int, default=0, help="quick test: one image per surface, at most N")
    ap.add_argument("--out", default="v2/phase2/results")
    args = ap.parse_args()

    out = Path(args.out + "_test" if args.limit else args.out)   # a test never mixes with the real run
    out.mkdir(parents=True, exist_ok=True)
    sizes = SWEEPS[args.sweep]
    df = run(args, sizes, out / f"{args.sweep}_per_image.csv")
    summary = summarize(df, sizes)
    summary.to_csv(out / f"{args.sweep}_summary.csv")
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.max_rows", 100):
        print(summary)
    print("saved in", out)


if __name__ == "__main__":
    main()
