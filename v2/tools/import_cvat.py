"""
Add a CVAT export ("CVAT for images 1.1") to the RoadSense dataset, in the train split.

For every annotated image that is still in dataset/preannotate:
    mask     road polygons (or closed polylines) -> dataset/train/masks/<id>.png (0 = not road, 1 = road)
    image    moved from dataset/preannotate/images to dataset/train/images
    preview  dataset/previews/<id>.jpg (road in blue, to check by eye)
    index    split, file, mask and road_fraction updated in dataset/index.csv
             (the old index is kept as index_backup_<date>.csv)

Without --apply, nothing in the dataset changes: previews go to v2/tools/import_check.

Run from the RoadSense folder:
    python v2/tools/import_cvat.py             (check: newest CVAT zip in Downloads)
    python v2/tools/import_cvat.py --apply
    python v2/tools/import_cvat.py --export "C:/path/to/export.zip"
"""

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from build_dataset import preview, rasterize  # noqa: E402  (same masks as the rest of the dataset)

# Same streets as the test set: keep them out of training.
TOO_CLOSE_TO_TEST = {"0125", "0126", "0165", "0166"} | {f"{i:04d}" for i in range(196, 208)}


def read_xml(path):
    """Bytes of the annotation XML, from a CVAT zip or from an .xml file (None if there is none)."""
    if path.suffix.lower() == ".xml":
        return path.read_bytes()
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.split("/")[-1] == "annotations.xml"]
        return z.read(names[0]) if names else None


def newest_export(folder):
    zips = sorted(folder.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in zips:
        if read_xml(path) is not None:
            return path
    sys.exit(f"No zip with annotations.xml in {folder}. Give its path with --export.")


def close_polylines(image, tol=15):
    """
    Turn every open polyline into a polygon, so that rasterize() can fill it.
    If the line starts on one border of the image and ends on the next one (left
    and bottom for example), the corner between them is part of the road: add it.
    """
    h, w = int(image.get("height")), int(image.get("width"))
    for shape in image.iter("polyline"):
        points = [[float(v) for v in p.split(",")] for p in shape.get("points").split(";")]
        (x1, y1), (x2, y2) = points[0], points[-1]
        for cx, cy in [(0, 0), (w, 0), (0, h), (w, h)]:
            def on_side(x, y):
                return abs(x - cx) <= tol, abs(y - cy) <= tol
            (v1, h1), (v2, h2) = on_side(x1, y1), on_side(x2, y2)
            if (v1 and h2 and not v2 and not h1) or (h1 and v2 and not v1 and not h2):
                points.append([cx, cy])
        shape.tag = "polygon"
        shape.set("points", ";".join(f"{x},{y}" for x, y in points))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, help="CVAT zip or annotations.xml (default: newest in Downloads)")
    ap.add_argument("--data", type=Path, default=Path("dataset"))
    ap.add_argument("--apply", action="store_true", help="really update the dataset")
    args = ap.parse_args()

    export = args.export or newest_export(Path.home() / "Downloads")
    xml = read_xml(export)
    if xml is None:
        sys.exit(f"No annotations.xml in {export}. Export again as 'CVAT for images 1.1'.")
    print("export:", export)

    index_path = args.data / "index.csv"
    index = pd.read_csv(index_path, dtype={"id": str}).set_index("id", drop=False)
    by_name = {**{n: i for i, n in index["source_file"].items()},
               **{Path(f).name: i for i, f in index["file"].items()}}

    ready = []                                    # (id, image, mask), checked before anything is written
    for image in list(ET.fromstring(xml).iter("image")):
        name = Path(image.get("name")).name
        i = by_name.get(name)
        if i is None:
            print(f"  skip  {name}: not in index.csv")
        elif index.at[i, "split"] != "preannotate":
            print(f"  skip  {i}: already in {index.at[i, 'split']}")
        elif i in TOO_CLOSE_TO_TEST:
            print(f"  skip  {i}: same street as the test set")
        else:
            close_polylines(image)
            mask = rasterize(image, int(image.get("height")), int(image.get("width")))
            img = cv2.imread(str(args.data / index.at[i, "file"]))
            if img is None or img.shape[:2] != mask.shape:
                print(f"  skip  {i}: image missing, or its size differs from the export")
            elif not mask.any():
                print(f"  skip  {i}: no 'road' shape drawn")
            else:
                ready.append((i, img, mask))
                print(f"  ok    {i}  {index.at[i, 'surface']}  road = {mask.mean():.0%} of the image")
    if not ready:
        sys.exit("Nothing to add.")

    previews = args.data / "previews" if args.apply else Path("v2/tools/import_check")
    previews.mkdir(parents=True, exist_ok=True)
    for i, img, mask in ready:
        cv2.imwrite(str(previews / f"{i}.jpg"), preview(img, mask))
    if not args.apply:
        print(f"\nCheck only, dataset unchanged. Look at the {len(ready)} previews in {previews},"
              " then run again with --apply.")
        return

    backup = args.data / f"index_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
    shutil.copy2(index_path, backup)
    for sub in ["images", "masks"]:
        (args.data / "train" / sub).mkdir(parents=True, exist_ok=True)
    for i, _, mask in ready:
        cv2.imwrite(str(args.data / "train" / "masks" / f"{i}.png"), mask)
        shutil.move(args.data / index.at[i, "file"], args.data / "train" / "images" / f"{i}.jpg")
        index.at[i, "split"] = "train"
        index.at[i, "file"] = f"train/images/{i}.jpg"
        index.at[i, "mask"] = f"train/masks/{i}.png"
        index.at[i, "road_fraction"] = round(float(mask.mean()), 3)
    index.to_csv(index_path, index=False)
    print(f"\n{len(ready)} images added to train. Old index: {backup}")
    print(index["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
