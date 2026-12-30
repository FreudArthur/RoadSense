"""
Phase 1 (RoadSense V2): build cue images from one photo.

    shape-only   : texture removed, edges and colour regions kept
    texture-only : shape removed, local texture kept

Idea taken from Heinert et al. 2025, "Shape Bias and Robustness Evaluation via
Cue Decomposition for Image Classification and Segmentation" (arXiv 2503.12453).

Differences with the paper (on purpose, to start fast):
- shape-only uses OpenCV's edge-preserving filter (3 passes), not EED
  (edge-enhancing diffusion). Same idea, "smooth without crossing edges".
  Swap it for EED later if the results are worth it.
- texture-only follows the paper: random Voronoi cells, each one filled with
  content taken from a randomly shifted copy of the image. The road mask is
  shifted with the content, so each pixel keeps its true label.

Quick visual check (from the RoadSense folder):
    python v2/phase1/cues.py --ids 0009 0029 0041
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


# ---------- shape-only ----------

def make_shape(img, method="epf"):
    """
    Remove texture, keep edges. img: uint8 HxWx3.
    Both methods average pixels that are close AND have a similar colour, so
    flat areas (sand grain, asphalt grain) get smoothed but strong edges survive.
    Tested on 0009 (unpaved): 'epf' removes the sand grain, 'bilateral' leaves
    some footprints visible.
    """
    out = img.copy()
    if method == "epf":
        for _ in range(3):
            out = cv2.edgePreservingFilter(out, flags=cv2.RECURS_FILTER, sigma_s=60, sigma_r=0.4)
    elif method == "bilateral":
        for _ in range(15):
            out = cv2.bilateralFilter(out, d=15, sigmaColor=60, sigmaSpace=15)
    else:
        raise ValueError(f"unknown shape method: {method}")
    return out


# ---------- texture-only ----------

def voronoi_labels(h, w, n_cells, rng):
    """Cell number of every pixel: index of the nearest random site."""
    sites = np.stack([rng.uniform(0, h, n_cells), rng.uniform(0, w, n_cells)], axis=1)
    ys, xs = np.mgrid[0:h, 0:w]
    best = np.zeros((h, w), np.int32)
    best_d = np.full((h, w), np.inf, np.float32)
    for k, (sy, sx) in enumerate(sites):          # one site at a time keeps memory low
        d = (ys - sy) ** 2 + (xs - sx) ** 2
        closer = d < best_d
        best[closer] = k
        best_d[closer] = d[closer]
    return best


def make_texture(img, mask, n_cells=32, seed=0):
    """
    Shuffle the image into Voronoi cells. Each cell gets the content found at a
    random offset (dy, dx); the mask gets the same offset.
    Returns (texture_img, texture_mask).
    """
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    labels = voronoi_labels(h, w, n_cells, rng)
    out_img = np.zeros_like(img)
    out_mask = np.zeros_like(mask)

    for k in range(n_cells):
        ys, xs = np.nonzero(labels == k)
        if len(ys) == 0:
            continue
        # Offsets that keep the whole shifted cell inside the image
        dy = rng.integers(-ys.min(), h - ys.max())
        dx = rng.integers(-xs.min(), w - xs.max())
        out_img[ys, xs] = img[ys + dy, xs + dx]
        out_mask[ys, xs] = mask[ys + dy, xs + dx]
    return out_img, out_mask


# ---------- visual check ----------

def overlay(img, mask):
    out = img.copy()
    out[mask == 1] = (0.5 * out[mask == 1] + np.array([0, 60, 120])).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder that contains index.csv")
    ap.add_argument("--ids", nargs="+", default=["0009", "0029", "0041"])
    ap.add_argument("--out", default="v2/phase1/previews")
    ap.add_argument("--cells", type=int, default=32)
    ap.add_argument("--shape-method", default="epf", choices=["epf", "bilateral"])
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in args.ids:
        img = cv2.imread(str(data / "test" / "images" / f"{i}.jpg"))
        mask = cv2.imread(str(data / "test" / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        shape = make_shape(img, args.shape_method)
        tex, tex_mask = make_texture(img, mask, args.cells)
        row = np.hstack([overlay(img, mask), shape, overlay(tex, tex_mask)])
        row = cv2.resize(row, (row.shape[1] // 3, row.shape[0] // 3))
        cv2.imwrite(str(out / f"{i}_original_shape_texture.jpg"), row)
        print("saved", out / f"{i}_original_shape_texture.jpg")


if __name__ == "__main__":
    main()
