"""
Build the clean, numbered RoadSense dataset from the CVAT exports.

Output (folder `dataset/` by default):
    dataset/test/images/0001.jpg         dataset/test/masks/0001.png
    dataset/train/images/0065.jpg        dataset/train/masks/0065.png
    dataset/preannotate/images/0124.jpg  (no masks yet)
    dataset/previews/0001.jpg            small overlays to check masks by eye
    dataset/index.csv                    id <-> original frame, surface, weather...

Masks: 0 = background, 1 = road (they look black in an image viewer, this is
normal; use the previews to check them).

Numbering is global and stable: test first, then train, then preannotate,
each sorted by original file name. One number always means the same image.

Usage (from the RoadSense folder):
    python build_dataset.py
"""

import argparse
import csv
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

# (CVAT export, folder with the annotated images, manifest, split, CVAT task)
ANNOTATED = [
    ("annotation/test_seed_annoted/annotations.xml", "annotation/test", "frames/manifest.csv", "test", "main"),
    ("annotation/test_seed_asphalt_annoted/annotations.xml", "annotation_asphalt/test", "asphalt/frames/manifest.csv", "test", "asphalt"),
    ("annotation/train_seed_annoted/annotations.xml", "annotation/train_seed", "frames/manifest.csv", "train", "main"),
    ("annotation/train_seed_asphalt_annoted/annotations.xml", "annotation_asphalt/train_seed", "asphalt/frames/manifest.csv", "train", "asphalt"),
]
# (folder with images still to annotate, manifest, CVAT task)
UNLABELED = [
    ("annotation/train_preannotate", "frames/manifest.csv", "main"),
    ("annotation_asphalt/train_preannotate", "asphalt/frames/manifest.csv", "asphalt"),
]
SPLIT_ORDER = {"test": 0, "train": 1, "preannotate": 2}
INDEX_FIELDS = ["id", "split", "file", "mask", "source_file", "video", "time_s", "surface",
                "lighting", "weather", "note", "exclude_from_eval", "road_fraction", "cvat_task"]


def decode_cvat_rle(rle, left, top, width, height, shape):
    """CVAT brush mask: run lengths over its bounding box, starting with background."""
    counts = [int(float(v)) for v in rle.split(",") if v.strip()]
    flat = np.zeros(width * height, np.uint8)
    pos, value = 0, 0
    for c in counts:
        flat[pos:pos + c] = value
        pos += c
        value = 1 - value
    full = np.zeros(shape, np.uint8)
    box = flat[: width * height].reshape(height, width)
    h = min(height, shape[0] - top)
    w = min(width, shape[1] - left)
    full[top:top + h, left:left + w] = box[:h, :w]
    return full


def rasterize(image_el, height, width):
    """Draw every shape of one CVAT image, lowest z_order first. road -> 1, any other label -> 0."""
    mask = np.zeros((height, width), np.uint8)
    shapes = [s for s in image_el if s.tag in ("polygon", "box", "mask")]
    shapes.sort(key=lambda s: int(s.get("z_order", "0")))
    for s in shapes:
        value = 1 if s.get("label") == "road" else 0
        if s.tag == "polygon":
            pts = np.array([[float(v) for v in xy.split(",")] for xy in s.get("points").split(";")])
            cv2.fillPoly(mask, [pts.round().astype(np.int32)], value)
        elif s.tag == "box":
            x1, y1 = int(round(float(s.get("xtl")))), int(round(float(s.get("ytl"))))
            x2, y2 = int(round(float(s.get("xbr")))), int(round(float(s.get("ybr"))))
            mask[y1:y2, x1:x2] = value
        else:
            m = decode_cvat_rle(s.get("rle"), int(s.get("left")), int(s.get("top")),
                                int(s.get("width")), int(s.get("height")), mask.shape)
            mask[m == 1] = value
    return mask


def load_manifests(root):
    meta = {}
    for path in {m for _, _, m, _, _ in ANNOTATED} | {m for _, m, _ in UNLABELED}:
        with open(root / path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta[row["file"]] = row
    return meta


def preview(img, mask):
    ov = img.copy()
    ov[mask == 1] = (0.45 * ov[mask == 1] + np.array([140, 80, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, contours, -1, (0, 255, 255), 6)
    return cv2.resize(ov, (ov.shape[1] // 3, ov.shape[0] // 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="RoadSense folder")
    ap.add_argument("--out", default="dataset")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out}/ already exists. Delete or rename it first.")

    meta = load_manifests(root)
    items = []
    for xml_path, img_dir, _, split, task in ANNOTATED:
        tree = ET.parse(root / xml_path).getroot()
        for im in tree.findall("image"):
            name = im.get("name").split("/")[-1]
            items.append(dict(split=split, source_file=name, img=root / img_dir / name, el=im, task=task))
    for img_dir, _, task in UNLABELED:
        for p in sorted((root / img_dir).glob("*.jpg")):
            items.append(dict(split="preannotate", source_file=p.name, img=p, el=None, task=task))

    items.sort(key=lambda it: (SPLIT_ORDER[it["split"]], it["source_file"]))
    seen = set()
    for it in items:
        if it["source_file"] in seen:
            raise SystemExit(f"Duplicate image: {it['source_file']}")
        seen.add(it["source_file"])

    (out / "previews").mkdir(parents=True)
    rows = []
    for i, it in enumerate(items, start=1):
        num = f"{i:04d}"
        split_dir = out / it["split"]
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        if not it["img"].exists():
            raise SystemExit(f"Missing image: {it['img']}")
        shutil.copy2(it["img"], split_dir / "images" / f"{num}.jpg")

        m = meta.get(it["source_file"], {})
        row = {
            "id": num, "split": it["split"], "file": f"{it['split']}/images/{num}.jpg", "mask": "",
            "source_file": it["source_file"], "video": m.get("video", ""), "time_s": m.get("time_s", ""),
            "surface": m.get("surface", ""), "lighting": m.get("lighting", ""), "weather": m.get("weather", ""),
            "note": m.get("note", ""), "exclude_from_eval": int("exclude_from_eval" in m.get("note", "")),
            "road_fraction": "", "cvat_task": it["task"],
        }
        if it["el"] is not None:
            img = cv2.imread(str(it["img"]))
            h, w = img.shape[:2]
            if (int(it["el"].get("height")), int(it["el"].get("width"))) != (h, w):
                raise SystemExit(f"Size mismatch between image and annotation: {it['source_file']}")
            mask = rasterize(it["el"], h, w)
            (split_dir / "masks").mkdir(exist_ok=True)
            cv2.imwrite(str(split_dir / "masks" / f"{num}.png"), mask)
            cv2.imwrite(str(out / "previews" / f"{num}.jpg"), preview(img, mask), [cv2.IMWRITE_JPEG_QUALITY, 80])
            row["mask"] = f"{it['split']}/masks/{num}.png"
            row["road_fraction"] = round(float(mask.mean()), 3)
        rows.append(row)

    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)

    for s in SPLIT_ORDER:
        n = sum(r["split"] == s for r in rows)
        print(f"{s:12s} {n:4d} images")
    print(f"Excluded from evaluation: {sum(r['exclude_from_eval'] for r in rows)}")
    print(f"Dataset written to {out}/  (check a few images in {out}/previews/)")


if __name__ == "__main__":
    main()
