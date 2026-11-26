"""
Détection sur une image, un dossier d'images ou une vidéo, avec le modèle ONNX.

N'utilise que ONNX Runtime + OpenCV (pas de PyTorch) : c'est la même chaîne que
celle qu'on embarquerait sur un drone. Écrit les images (ou la vidéo) annotées et
un fichier detections.csv (une ligne par objet).

Couleurs des boîtes : rose = personnes, jaune = deux et trois-roues, bleu = véhicules.

Usage :
    python scripts/predict.py photo_drone.jpg
    python scripts/predict.py dossier_images/ --conf 0.3
    python scripts/predict.py vol.mp4 --out sorties/vol
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from onnx_detector import ONNXDetector

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}
# Groupe de chaque classe : 0 personnes, 1 deux et trois-roues, 2 véhicules
GROUPE = [0, 0, 1, 2, 2, 2, 1, 1, 2, 1]
COULEURS_BGR = [(139, 61, 255), (31, 210, 255), (255, 199, 37)]


def draw(image_bgr: np.ndarray, det: dict, names: list[str], labels: bool) -> np.ndarray:
    out = image_bgr.copy()
    lw = max(2, round(out.shape[1] / 700))
    for (x1, y1, x2, y2), s, c in zip(det["boxes"], det["scores"], det["classes"]):
        col = COULEURS_BGR[GROUPE[int(c)]]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, lw)
        if labels:
            txt = f"{names[int(c)]} {s:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (int(x1), int(y1) - th - 4), (int(x1) + tw + 4, int(y1)), col, -1)
            cv2.putText(out, txt, (int(x1) + 2, int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source", help="image, dossier d'images ou vidéo")
    p.add_argument("--model", default="docs/models/n960.onnx")
    p.add_argument("--conf", type=float, default=0.25, help="seuil de confiance")
    p.add_argument("--iou", type=float, default=0.5, help="seuil IoU de la NMS")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--labels", action="store_true", help="écrire la classe et le score sur chaque boîte")
    p.add_argument("--out", default="sorties/predict")
    args = p.parse_args()

    det = ONNXDetector(args.model)
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, temps = [], []

    def run(frame_bgr: np.ndarray, nom: str) -> np.ndarray:
        t0 = time.perf_counter()
        d = det(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), args.conf, args.iou, args.max_det)
        temps.append((time.perf_counter() - t0) * 1000)
        for (x1, y1, x2, y2), s, c in zip(d["boxes"], d["scores"], d["classes"]):
            rows.append([nom, det.names[int(c)], round(float(s), 4), *(round(float(v), 1) for v in (x1, y1, x2, y2))])
        return draw(frame_bgr, d, det.names, args.labels)

    if src.suffix.lower() in VIDEOS:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out / f"{src.stem}_det.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(run(frame, f"{src.stem}#{i:05d}"))
            i += 1
        cap.release()
        writer.release()
    else:
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGES) if src.is_dir() else [src]
        if not files:
            raise SystemExit(f"Aucune image trouvée dans {src}")
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"[predict] illisible : {f}")
                continue
            cv2.imwrite(str(out / f"{f.stem}_det.jpg"), run(img, f.name))

    with (out / "detections.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "classe", "score", "x1", "y1", "x2", "y2"])
        w.writerows(rows)
    print(f"[predict] {len(temps)} image(s), {len(rows)} objets, "
          f"{np.mean(temps):.0f} ms/image en moyenne (pré et post-traitement compris)")
    print(f"[predict] résultats dans {out}/")


if __name__ == "__main__":
    main()
