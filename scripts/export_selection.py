"""
Copy the images selected for annotation into one folder per split,
ready to upload to CVAT.

Run AFTER `python fix_orientation.py --frames frames --apply`
so that the copied images are already correctly oriented.

Usage:
    python export_selection.py --frames frames --out annotation

Result:
    annotation/test/                50 images, annotate from scratch (never pre-annotated)
    annotation/train_seed/          ~50 images, annotate from scratch
    annotation/train_preannotate/   ~100 images, will receive draft masks to correct
    annotation/selection.csv        file, split, surface, lighting, note

Split rule: test images come from videos (or time blocks) that never appear
in train, so the test score is not inflated by near-duplicate frames.
"""

import argparse
import csv
import shutil
from pathlib import Path

SPLITS = ("test", "train_seed", "train_preannotate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--out", default="annotation")
    args = ap.parse_args()

    frames = Path(args.frames)
    out = Path(args.out)
    for s in SPLITS:
        (out / s).mkdir(parents=True, exist_ok=True)

    with open(frames / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") in SPLITS]

    copied, missing = 0, []
    for r in rows:
        src = frames / r["file"]
        if not src.exists():
            missing.append(r["file"])
            continue
        shutil.copy2(src, out / r["split"] / r["file"])
        copied += 1

    with open(out / "selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "surface", "lighting", "note"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ["file", "split", "surface", "lighting", "note"]})

    for s in SPLITS:
        print(f"{s:20s} {sum(1 for r in rows if r['split'] == s):4d} images")
    print(f"Copied {copied} images into {out}/")
    if missing:
        print(f"WARNING: {len(missing)} files not found (first: {missing[0]})")


if __name__ == "__main__":
    main()
