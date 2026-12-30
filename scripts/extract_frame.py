"""
Extraction d'images depuis les vidéos de route.
 
- 1 image toutes les 2 secondes (modifiable avec --fps)
- écarte les images floues (variance du Laplacien)
- écarte les quasi-doublons (hash perceptuel dHash), par exemple aux feux rouges
- les images écartées vont dans frames/_rejected pour que tu puisses vérifier les seuils
- écrit frames/manifest.csv : une ligne par image extraite
 
Installation :  pip install opencv-python numpy
Utilisation :   python extract_frames.py --input data --output frames
"""
 
import argparse
import csv
from pathlib import Path
 
import cv2
import numpy as np
 
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}
 
 
def blur_score(gray):
    # Plus le score est bas, plus l'image est floue
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
 
 
def dhash(gray, size=8):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return np.packbits(diff.flatten())
 
 
def hamming(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())
 
 
def process_video(path, out_dir, rej_dir, target_fps, blur_thresh, hash_dist, writer):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  [!] impossible d'ouvrir {path.name}")
        return 0, 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(video_fps / target_fps))
    recent_hashes = []  # hash des dernières images gardées
    idx, kept, rejected = 0, 0, 0
 
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / video_fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Score de netteté calculé à taille fixe pour être comparable entre vidéos
            gray_small = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])))
            score = blur_score(gray_small)
            h = dhash(gray_small)
 
            reason = ""
            if score < blur_thresh:
                reason = "flou"
            elif any(hamming(h, r) <= hash_dist for r in recent_hashes):
                reason = "doublon"
 
            name = f"{path.stem}_f{idx:06d}.jpg"  # numéro de l'image dans la vidéo
            if reason:
                cv2.imwrite(str(rej_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                rejected += 1
            else:
                cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                recent_hashes = (recent_hashes + [h])[-5:]
                kept += 1
 
            writer.writerow({
                "file": name,
                "video": path.name,
                "time_s": round(t, 1),
                "blur_score": round(score, 1),
                "kept": int(not reason),
                "reason": reason,
                "surface": "",  # à remplir : goudron / pave / terre
            })
        idx += 1
 
    cap.release()
    return kept, rejected
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data", help="dossier des vidéos")
    ap.add_argument("--output", default="frames", help="dossier de sortie")
    ap.add_argument("--fps", type=float, default=0.5, help="images extraites par seconde (0.5 = 1 toutes les 2 s)")
    ap.add_argument("--blur-thresh", type=float, default=60.0, help="seuil de netteté (plus haut = plus strict)")
    ap.add_argument("--hash-dist", type=int, default=5, help="distance max pour considérer deux images comme doublons")
    args = ap.parse_args()
 
    in_dir, out_dir = Path(args.input), Path(args.output)
    rej_dir = out_dir / "_rejected"
    out_dir.mkdir(parents=True, exist_ok=True)
    rej_dir.mkdir(exist_ok=True)
 
    videos = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        print(f"Aucune vidéo trouvée dans {in_dir}")
        return
 
    total_k, total_r = 0, 0
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "video", "time_s", "blur_score", "kept", "reason", "surface"])
        writer.writeheader()
        for v in videos:
            k, r = process_video(v, out_dir, rej_dir, args.fps, args.blur_thresh, args.hash_dist, writer)
            print(f"{v.name:40s} gardées: {k:4d}   écartées: {r:4d}")
            total_k += k
            total_r += r
 
    print(f"\nTotal : {total_k} images gardées, {total_r} écartées")
    print(f"Images dans {out_dir}/, écartées dans {rej_dir}/, détails dans {out_dir}/manifest.csv")
 
 
if __name__ == "__main__":
    main()