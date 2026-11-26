"""
Étape 1 - Préparation des données VisDrone pour YOLO.

Ce script :
  1. décompresse les archives VisDrone (train, val, test-dev) ;
  2. convertit chaque annotation VisDrone au format YOLO ;
  3. écrit le fichier VisDrone.yaml qui décrit le dataset pour Ultralytics.

Format VisDrone (une ligne par objet, en pixels) :
    x_gauche, y_haut, largeur, hauteur, score, categorie, troncature, occlusion
    - categorie 0 = "ignored regions" (zones à ignorer) -> on l'écarte
    - categorie 11 = "others" (objets non classés)        -> on l'écarte
    - categories 1 à 10 = les vraies classes             -> on les garde

Format YOLO (une ligne par objet, valeurs normalisées entre 0 et 1) :
    classe  x_centre  y_centre  largeur  hauteur
    - la classe est renumérotée de 0 à 9
    - les coordonnées sont divisées par la largeur/hauteur de l'image

Usage (depuis le dossier du projet) :
    python scripts/prepare_data.py
    python scripts/prepare_data.py --zips data/zips --out data/VisDrone
"""

import argparse
import zipfile
from pathlib import Path

from PIL import Image

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
SPLITS = {"train": "VisDrone2019-DET-train",
          "val": "VisDrone2019-DET-val",
          "test": "VisDrone2019-DET-test-dev"}


def unzip_all(zips: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for folder in SPLITS.values():
        if (out / folder / "images").exists():
            print(f"[unzip] {folder} déjà décompressé")
            continue
        archive = zips / f"{folder}.zip"
        print(f"[unzip] {archive.name} ...")
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)


def convert_split(split_dir: Path) -> dict:
    """Crée split_dir/labels/*.txt au format YOLO à partir de split_dir/annotations."""
    labels_dir = split_dir / "labels"
    labels_dir.mkdir(exist_ok=True)
    stats = {"images": 0, "objets_gardes": 0, "objets_ecartes": 0}

    for ann in sorted((split_dir / "annotations").glob("*.txt")):
        img_path = split_dir / "images" / f"{ann.stem}.jpg"
        w_img, h_img = Image.open(img_path).size  # lit seulement l'en-tête de l'image
        lines = []
        for row in ann.read_text().strip().splitlines():
            vals = [int(v) for v in row.strip().rstrip(",").split(",")[:8]]
            x, y, w, h, score, cat = vals[:6]
            if cat < 1 or cat > 10 or w <= 0 or h <= 0:
                stats["objets_ecartes"] += 1
                continue
            xc = (x + w / 2) / w_img
            yc = (y + h / 2) / h_img
            lines.append(f"{cat - 1} {xc:.6f} {yc:.6f} {w / w_img:.6f} {h / h_img:.6f}")
            stats["objets_gardes"] += 1
        (labels_dir / ann.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["images"] += 1
    return stats


def write_yaml(out: Path) -> Path:
    yaml_path = out / "VisDrone.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml_path.write_text(
        f"# Dataset VisDrone2019-DET au format YOLO (généré par prepare_data.py)\n"
        f"path: {out.resolve()}\n"
        f"train: {SPLITS['train']}/images\n"
        f"val: {SPLITS['val']}/images\n"
        f"test: {SPLITS['test']}/images\n"
        f"names:\n{names}\n"
    )
    return yaml_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zips", default="data/zips", help="dossier des archives .zip")
    p.add_argument("--out", default="data/VisDrone", help="dossier de sortie")
    args = p.parse_args()
    zips, out = Path(args.zips), Path(args.out)

    unzip_all(zips, out)
    for split, folder in SPLITS.items():
        s = convert_split(out / folder)
        print(f"[convert] {split:5s}: {s['images']} images, "
              f"{s['objets_gardes']} objets gardés, {s['objets_ecartes']} écartés")
    print(f"[yaml] {write_yaml(out)}")


if __name__ == "__main__":
    main()
