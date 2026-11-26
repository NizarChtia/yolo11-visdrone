"""
Étape 3 - Que sait faire le modèle COCO AVANT fine-tuning ?

On applique YOLO11 pré-entraîné sur COCO (sans l'adapter) à des images VisDrone
de validation, et on compare le nombre d'objets détectés au nombre d'objets annotés.
Les classes COCO utiles ici sont : person, bicycle, car, motorcycle, bus, truck.

But : montrer (figure pour le rapport) pourquoi le fine-tuning est nécessaire :
vue aérienne, objets minuscules, scènes denses -> le modèle COCO en rate beaucoup.

Usage :
    python scripts/demo_coco.py                # 4 images de validation
    python scripts/demo_coco.py --model yolo11s.pt --n 6
"""

import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

COCO_UTILES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/VisDrone/VisDrone.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", default="resultats/coco_avant_finetuning")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    val_dir = Path(cfg["path"]) / cfg["val"]
    random.seed(0)
    images = random.sample(sorted(val_dir.glob("*.jpg")), args.n)

    model = YOLO(args.model)  # télécharge les poids COCO la première fois
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lignes = ["image;objets_annotes;objets_detectes_COCO"]
    for img in images:
        r = model.predict(img, imgsz=args.imgsz, classes=COCO_UTILES, conf=0.25, verbose=False)[0]
        r.save(filename=str(out / f"{img.stem}_coco.jpg"))
        n_gt = len((val_dir.parent / "labels" / f"{img.stem}.txt").read_text().splitlines())
        lignes.append(f"{img.stem};{n_gt};{len(r.boxes)}")
    (out / "comptage.csv").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes))
    print(f"[demo] images annotées dans {out}/")


if __name__ == "__main__":
    main()
