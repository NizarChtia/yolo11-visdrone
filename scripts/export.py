"""
Export d'un modèle entraîné (.pt) vers ONNX, le format lu par les moteurs
d'inférence embarqués (ONNX Runtime, TensorRT, OpenVINO...).

La taille d'entrée est fixe (export statique) : celle de l'entraînement par défaut.

Usage :
    python scripts/export.py --weights weights/n960.pt
    python scripts/export.py --weights weights/s640.pt --out docs/models/s640.onnx
    python scripts/export.py --weights weights/n960.pt --half   # FP16, pour GPU uniquement
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=None, help="par défaut : celle de l'entraînement")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--half", action="store_true", help="poids en FP16 (nécessite un GPU à l'export)")
    p.add_argument("--out", default=None, help="chemin du .onnx (par défaut : docs/models/<nom>.onnx)")
    args = p.parse_args()

    model = YOLO(args.weights)
    imgsz = args.imgsz or model.ckpt.get("train_args", {}).get("imgsz", 640)
    path = Path(model.export(format="onnx", imgsz=imgsz, opset=args.opset, simplify=True,
                             half=args.half, device=0 if args.half else "cpu"))
    dest = Path(args.out or f"docs/models/{Path(args.weights).stem}.onnx")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, dest)
    print(f"[export] {dest} ({dest.stat().st_size / 1e6:.1f} Mo, entrée {imgsz}x{imgsz})")


if __name__ == "__main__":
    main()
