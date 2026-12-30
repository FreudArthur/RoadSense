"""
Phase 2 (RoadSense V2): which errors change with the input size?

IoU drops for two opposite reasons:
    missed  true road that the model does not call road (we record the class it gives instead)
    extra   pixels that are not road, but that the model calls road

Outputs (in --out):
    errors_summary.csv   per model x surface x size, in % of the true road:
                         missed, extra, and the missed part that goes to sidewalk / terrain / other
    pictures/<id>_<model>.jpg   one panel per size: red = missed, blue = extra

Run from the RoadSense folder:
    python v2/phase2/where_errors_go.py --limit 2     (quick test)
    python v2/phase2/where_errors_go.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from run_phase1 import load_models, predict_classes  # noqa: E402

SIZES = [(384, 216), (768, 432), (1536, 864)]          # (height, width)
RED, BLUE = (0, 0, 255), (255, 80, 0)                  # BGR


def panel(img, missed, extra, title):
    out = img.copy()
    for area, color in [(missed, RED), (extra, BLUE)]:
        out[area] = (0.4 * out[area] + 0.6 * np.array(color)).astype(np.uint8)
    out = cv2.resize(out, (432, 768), interpolation=cv2.INTER_AREA)
    cv2.putText(out, title, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("dataset"))
    ap.add_argument("--ft-weights", default="results/segformer_b0_roadsense_train59.pt")
    ap.add_argument("--surfaces", nargs="+", default=["pavers", "unpaved"])
    ap.add_argument("--limit", type=int, default=0, help="quick test: first N images of each surface")
    ap.add_argument("--out", type=Path, default=Path("v2/phase2/errors"))
    args = ap.parse_args()

    index = pd.read_csv(args.data / "index.csv", dtype={"id": str})
    test = index[(index.split == "test") & (index.exclude_from_eval == 0) & index.surface.isin(args.surfaces)]
    if args.limit:
        test = test.groupby("surface").head(args.limit)
    pictures = args.out / "pictures"
    pictures.mkdir(parents=True, exist_ok=True)

    # The fine-tuned model has no sidewalk or terrain class: zero-shot models only.
    models = {n: m for n, m in load_models(args.ft_weights).items() if n.endswith("zero_shot")}
    rows = []
    for k, (_, r) in enumerate(test.iterrows(), start=1):
        img = cv2.imread(str(args.data / r["file"]))
        truth = cv2.imread(str(args.data / r["mask"]), cv2.IMREAD_GRAYSCALE) == 1
        for name, (model, road, names) in models.items():
            panels = []
            for h, w in SIZES:
                cls = predict_classes(model, img, (h, w))
                missed, extra = truth & (cls != road), ~truth & (cls == road)
                rows.append({"model": name, "surface": r["surface"], "size": f"{h}x{w}",
                             "truth": int(truth.sum()), "missed": int(missed.sum()), "extra": int(extra.sum()),
                             "to_sidewalk": int((missed & (cls == names["sidewalk"])).sum()),
                             "to_terrain": int((missed & (cls == names["terrain"])).sum())})
                panels.append(panel(img, missed, extra, f"{h}x{w}"))
            cv2.imwrite(str(pictures / f"{r['id']}_{name}.jpg"), np.hstack(panels))
        print(f"[{k}/{len(test)}] {r['id']} {r['surface']}", flush=True)

    s = pd.DataFrame(rows)
    s["to_other"] = s.missed - s.to_sidewalk - s.to_terrain
    s = s.groupby(["surface", "model", "size"]).sum()
    s = (100 * s.drop(columns="truth").div(s.truth, axis=0)).round(1)
    order = {f"{h}x{w}": i for i, (h, w) in enumerate(SIZES)}
    s = s.sort_index(level="size", key=lambda x: x.map(order), sort_remaining=False)
    s = s.sort_index(level=["surface", "model"], sort_remaining=False, kind="stable")
    s.to_csv(args.out / "errors_summary.csv")
    print("\nIn % of the true road:\n" + s.to_string())
    print("saved in", args.out)


if __name__ == "__main__":
    main()
