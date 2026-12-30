"""
Fix the orientation of extracted frames (upside-down or sideways images)
and discard unusable ones.

The phone sometimes moved DURING a video, so orientation can change from one
frame to the next. Decisions are therefore stored per frame.

STEP 1, review (interactive):
    python fix_orientation.py --frames frames
    Keys:
      SPACE or ENTER : frame is correctly oriented, go to next
      r : rotate 90 degrees clockwise
      e : rotate 90 degrees counter-clockwise
      f : rotate 180 degrees
      x : unusable frame (too tilted, blurry...), will be discarded
      b : go back to previous frame
      q : save and quit (you can resume later)
    Each frame is shown with the rotation of the previous frame of the same
    video, so when nothing changes you just press SPACE.

    Review only some videos:
    python fix_orientation.py --frames frames --videos 20261001_073850 20261001_074258

STEP 2, apply (modifies files):
    python fix_orientation.py --frames frames --apply
    Rotates frames on disk and moves discarded frames to frames/_discarded.
    Original videos in data/ are never touched.

Decisions are stored in frames/orientation.csv. A frame that has already
been rotated is never rotated a second time.
"""

import argparse
import csv
import shutil
from pathlib import Path

import cv2

ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
FIELDS = ["file", "rotation", "discard", "applied"]


def load_decisions(csv_path):
    d = {}
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                d[row["file"]] = {
                    "rotation": int(row["rotation"]),
                    "discard": int(row["discard"]),
                    "applied": int(row["applied"]),
                }
    return d


def save_decisions(csv_path, d):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for name in sorted(d):
            w.writerow({"file": name, **d[name]})


def video_of(name):
    return name.rsplit("_f", 1)[0]


def rotate(img, deg):
    return img if deg % 360 == 0 else cv2.rotate(img, ROT[deg % 360])


def fit(img, max_h=860, max_w=1500):
    h, w = img.shape[:2]
    s = min(max_h / h, max_w / w, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s)))


def review(frames_dir, videos, d, csv_path):
    files = sorted(p.name for p in frames_dir.glob("*.jpg"))
    if videos:
        files = [f for f in files if video_of(f) in videos]
    if not files:
        print("No frame to review.")
        return

    # Resume at the first frame without a decision
    i = next((k for k, f in enumerate(files) if f not in d), len(files))
    if i == len(files):
        print("All frames already have a decision. Delete orientation.csv to start over.")
        return

    win = "Orientation  |  SPACE=ok  r/e=90  f=180  x=discard  b=back  q=quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while 0 <= i < len(files):
        name = files[i]
        img = cv2.imread(str(frames_dir / name))
        if img is None:
            i += 1
            continue

        if name in d:
            rot, disc = d[name]["rotation"], d[name]["discard"]
        else:
            # Propose the rotation of the previous frame of the same video
            prev = files[i - 1] if i > 0 else None
            rot = d[prev]["rotation"] if prev and prev in d and video_of(prev) == video_of(name) else 0
            disc = 0
        if name in d and d[name]["applied"]:
            print(f"{name} was already rotated on disk, skipping.")
            i += 1
            continue

        while True:
            view = fit(rotate(img, rot)).copy()
            label = f"{i + 1}/{len(files)}  {name}  rotation={rot}" + ("  [DISCARDED]" if disc else "")
            cv2.rectangle(view, (0, 0), (view.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(view, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(win, view)
            k = cv2.waitKey(0) & 0xFF

            if k in (32, 13):  # space / enter
                d[name] = {"rotation": rot, "discard": disc, "applied": 0}
                save_decisions(csv_path, d)
                i += 1
                break
            elif k == ord("r"):
                rot = (rot + 90) % 360
            elif k == ord("e"):
                rot = (rot - 90) % 360
            elif k == ord("f"):
                rot = (rot + 180) % 360
            elif k == ord("x"):
                disc = 1 - disc
            elif k == ord("b"):
                i = max(0, i - 1)
                break
            elif k in (ord("q"), 27):
                save_decisions(csv_path, d)
                cv2.destroyAllWindows()
                done = sum(1 for f in files if f in d)
                print(f"Saved: {done}/{len(files)} frames reviewed.")
                return

    cv2.destroyAllWindows()
    save_decisions(csv_path, d)
    print(f"Review finished: {len(files)} frames. Now run with --apply.")


def apply(frames_dir, d, csv_path):
    disc_dir = frames_dir / "_discarded"
    disc_dir.mkdir(exist_ok=True)
    n_rot = n_disc = 0
    for name, dec in d.items():
        if dec["applied"]:
            continue
        path = frames_dir / name
        if not path.exists():
            continue
        if dec["discard"]:
            shutil.move(str(path), str(disc_dir / name))
            n_disc += 1
        elif dec["rotation"] % 360:
            img = cv2.imread(str(path))
            cv2.imwrite(str(path), rotate(img, dec["rotation"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_rot += 1
        dec["applied"] = 1
    save_decisions(csv_path, d)
    print(f"{n_rot} frames rotated, {n_disc} frames moved to {disc_dir}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--videos", nargs="*", help="video prefixes to review (default: all)")
    ap.add_argument("--apply", action="store_true", help="apply decisions to files on disk")
    args = ap.parse_args()

    frames_dir = Path(args.frames)
    csv_path = frames_dir / "orientation.csv"
    d = load_decisions(csv_path)

    if args.apply:
        apply(frames_dir, d, csv_path)
    else:
        review(frames_dir, set(args.videos or []), d, csv_path)


if __name__ == "__main__":
    main()
