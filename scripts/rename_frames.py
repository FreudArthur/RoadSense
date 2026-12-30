"""Rename extracted frames to <prefix>0001.jpg, <prefix>0002.jpg, ... and update manifest.csv.

- order follows the manifest (video, then time)
- frames in _rejected/ are renamed too, numbering is shared
- the old name is kept in an "original_file" column
- run without --apply first to see what would change

    python rename_frames.py potholes/frames --prefix pothole_
    python rename_frames.py potholes/frames --prefix pothole_ --apply
"""

import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", help="folder containing manifest.csv")
    ap.add_argument("--prefix", default="", help="e.g. pothole_ -> pothole_0001.jpg")
    ap.add_argument("--apply", action="store_true", help="actually rename (default: dry run)")
    args = ap.parse_args()

    frames = Path(args.frames)
    manifest = frames / "manifest.csv"
    with open(manifest, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    if "original_file" in fields:
        raise SystemExit("manifest already has original_file: frames were already renamed.")

    rows.sort(key=lambda r: (r["video"], float(r["time_s"])))
    width = max(4, len(str(len(rows))))
    plan = []
    for i, r in enumerate(rows, 1):
        old = r["file"]
        new = f"{args.prefix}{i:0{width}d}{Path(old).suffix}"
        folder = frames if (frames / old).exists() else frames / "_rejected"
        if not (folder / old).exists():
            raise SystemExit(f"Missing file: {old}")
        plan.append((folder / old, folder / new))
        r["original_file"] = old
        r["file"] = new

    for src, dst in plan[:5]:
        print(f"{src.relative_to(frames)} -> {dst.relative_to(frames)}")
    print(f"... {len(plan)} files")
    if not args.apply:
        print("Dry run. Re-run with --apply to rename.")
        return

    # two passes so a new name can never overwrite a file not yet renamed
    for src, dst in plan:
        src.rename(src.with_name("tmp_" + dst.name))
    for src, dst in plan:
        dst.with_name("tmp_" + dst.name).rename(dst)

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "original_file"] + fields[1:])
        w.writeheader()
        w.writerows(rows)
    print(f"Renamed {len(plan)} files, manifest updated.")


if __name__ == "__main__":
    main()
