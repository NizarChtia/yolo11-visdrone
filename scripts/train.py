"""
Étape 4 - Entraînement (fine-tuning) de YOLO sur VisDrone.

Chaque appel = une expérience. Les courbes et les poids sont dans runs/<nom>/,
et une ligne de résumé est ajoutée à resultats/experiences.csv
(le tableau comparatif de ton rapport).

Règle : on change UN paramètre à la fois par rapport à la baseline.

Exemples :
    # baseline
    python scripts/train.py --name n640_base --model yolo11n.pt --imgsz 640 --epochs 30
    # effet de la résolution
    python scripts/train.py --name n960 --model yolo11n.pt --imgsz 960 --epochs 30
    # effet de la taille du modèle
    python scripts/train.py --name s640 --model yolo11s.pt --imgsz 640 --epochs 30
    # effet du pré-entraînement COCO (départ de zéro : fichier .yaml au lieu de .pt)
    python scripts/train.py --name n640_scratch --model yolo11n.yaml --imgsz 640 --epochs 30
    # n'importe quel autre réglage Ultralytics : --extra cle=valeur
    python scripts/train.py --name n640_nomosaic --extra mosaic=0
    python scripts/train.py --name n640_freeze10 --extra freeze=10
    python scripts/train.py --name n640_lr001 --extra lr0=0.001 optimizer=SGD
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO


def auto_device() -> str:
    if torch.cuda.is_available():
        return "0"      # GPU NVIDIA (Colab)
    if torch.backends.mps.is_available():
        return "mps"    # GPU Apple (Mac M1/M2/M3...)
    return "cpu"


def parse_extra(items):
    """Transforme ['mosaic=0', 'lr0=0.001'] en {'mosaic': 0, 'lr0': 0.001}."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        if v in ("True", "False"):
            v = v == "True"
        out[k] = v
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="nom de l'expérience (dossier dans runs/)")
    p.add_argument("--data", default="data/VisDrone/VisDrone.yaml")
    p.add_argument("--model", default="yolo11n.pt", help=".pt = pré-entraîné COCO, .yaml = de zéro")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=10, help="arrêt anticipé après N epochs sans progrès")
    p.add_argument("--fraction", type=float, default=1.0, help="part du train utilisée (0.1 = test rapide)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", default="runs")
    p.add_argument("--device", default=None)
    p.add_argument("--extra", nargs="*", help="autres réglages Ultralytics, ex: mosaic=0 lr0=0.001")
    args = p.parse_args()

    extra = parse_extra(args.extra)
    device = args.device or auto_device()
    print(f"[train] {args.name} | modèle {args.model} | imgsz {args.imgsz} | device {device} | extra {extra}")

    model = YOLO(args.model)
    t0 = time.time()
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=args.patience, fraction=args.fraction, seed=args.seed,
                deterministic=True, device=device, project=str(Path(args.project).resolve()), name=args.name,
                exist_ok=True, plots=True, **extra)
    duree_min = (time.time() - t0) / 60

    # Résumé : on lit les courbes et on garde la meilleure epoch (selon mAP50-95 en validation)
    save_dir = Path(model.trainer.save_dir)
    res = pd.read_csv(save_dir / "results.csv")
    res.columns = res.columns.str.strip()
    best = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
    ligne = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nom": args.name, "modele": args.model, "imgsz": args.imgsz,
        "epochs_faites": len(res), "meilleure_epoch": int(best["epoch"]),
        "batch": args.batch, "fraction": args.fraction, "seed": args.seed,
        "extra": " ".join(args.extra or []), "device": device,
        "val_precision": round(best["metrics/precision(B)"], 4),
        "val_rappel": round(best["metrics/recall(B)"], 4),
        "val_mAP50": round(best["metrics/mAP50(B)"], 4),
        "val_mAP50_95": round(best["metrics/mAP50-95(B)"], 4),
        "duree_min": round(duree_min, 1),
        "dossier": str(save_dir),
    }
    table = Path("resultats/experiences.csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            w.writeheader()
        w.writerow(ligne)
    print(f"[train] résumé ajouté à {table} : {ligne}")


if __name__ == "__main__":
    main()
