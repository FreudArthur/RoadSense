"""
Extract frames from road videos.

- 1 frame per second by default (--fps)
- drops blurry frames (variance of Laplacian)
- drops near-duplicates (dHash perceptual hash), e.g. at traffic lights
- dropped frames go to <output>/_rejected so thresholds can be checked
- writes <output>/manifest.csv with one row per sampled frame

Install:  pip install opencv-python numpy
Usage:    python extract_frames.py --input asphalt --output asphalt/frames --fps 1
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}
FIELDS = ["file", "video", "time_s", "blur_score", "kept", "reason", "width", "height"]


def blur_score(gray):
    """Lower score = blurrier image."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).flatten())


def hamming(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


def process_video(path, out_dir, rej_dir, target_fps, blur_thresh, hash_dist, writer):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  [!] cannot open {path.name}")
        return 0, 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(video_fps / target_fps))
    recent_hashes = []
    idx = kept = rejected = 0

    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / video_fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            # Fixed-width copy so blur scores are comparable across videos
            gray_small = cv2.resize(gray, (640, int(640 * h / w)))
            score = blur_score(gray_small)
            fh = dhash(gray_small)

            reason = ""
            if score < blur_thresh:
                reason = "blurry"
            elif any(hamming(fh, r) <= hash_dist for r in recent_hashes):
                reason = "duplicate"

            name = f"{path.stem}_f{idx:06d}.jpg"
            if reason:
                cv2.imwrite(str(rej_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                rejected += 1
            else:
                cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                recent_hashes = (recent_hashes + [fh])[-5:]
                kept += 1

            writer.writerow({
                "file": name, "video": path.name, "time_s": round(t, 1),
                "blur_score": round(score, 1), "kept": int(not reason),
                "reason": reason, "width": w, "height": h,
            })
        idx += 1

    cap.release()
    return kept, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with videos")
    ap.add_argument("--output", required=True, help="output folder for frames")
    ap.add_argument("--fps", type=float, default=1.0, help="frames extracted per second")
    ap.add_argument("--blur-thresh", type=float, default=60.0, help="sharpness threshold (higher = stricter)")
    ap.add_argument("--hash-dist", type=int, default=5, help="max hash distance to call two frames duplicates")
    args = ap.parse_args()

    in_dir, out_dir = Path(args.input), Path(args.output)
    rej_dir = out_dir / "_rejected"
    out_dir.mkdir(parents=True, exist_ok=True)
    rej_dir.mkdir(exist_ok=True)

    manifest = out_dir / "manifest.csv"
    if manifest.exists():
        raise SystemExit(f"{manifest} already exists. Choose another --output to avoid overwriting it.")

    videos = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"No video found in {in_dir}")

    total_k = total_r = 0
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for v in videos:
            k, r = process_video(v, out_dir, rej_dir, args.fps, args.blur_thresh, args.hash_dist, writer)
            print(f"{v.name:30s} kept: {k:4d}   rejected: {r:4d}")
            total_k += k
            total_r += r

    print(f"\nTotal: {total_k} frames kept, {total_r} rejected")
    print(f"Frames in {out_dir}/, rejected in {rej_dir}/, details in {manifest}")


if __name__ == "__main__":
    main()
