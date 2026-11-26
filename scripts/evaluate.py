"""
Étape 5 - Test final sur test-dev (à faire UNE SEULE FOIS par modèle retenu).

Calcule :
  - précision, rappel, mAP50, mAP50-95 globaux et PAR CLASSE (Ultralytics) ;
  - mAP PAR TAILLE d'objet (petit / moyen / grand) avec pycocotools,
    car Ultralytics ne le donne pas directement ;
  - la vitesse d'inférence (ms par image).
Option --conf / --iou : seuils de confiance et de NMS à étudier (étape 6).
Option --max-det : nombre maximal de détections gardées par image (300 par défaut).

Les résultats vont dans resultats/test/<nom>/ et une ligne dans resultats/test.csv.

Usage :
    python scripts/evaluate.py --weights runs/n640_base/weights/best.pt --name n640_base
    python scripts/evaluate.py --weights ... --name ... --split val   # pour régler conf/iou
"""

import argparse
import csv
import json
from pathlib import Path

import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO


def ground_truth_coco(img_dir: Path, names: dict, out_json: Path) -> dict:
    """Écrit les vraies boîtes au format COCO. Renvoie {nom_image: id_numérique}."""
    images, annotations, ids = [], [], {}
    for i, img in enumerate(sorted(img_dir.glob("*.jpg")), start=1):
        W, H = Image.open(img).size
        ids[img.stem] = i
        images.append({"id": i, "file_name": img.name, "width": W, "height": H})
        lab = img_dir.parent / "labels" / f"{img.stem}.txt"
        for line in lab.read_text().splitlines():
            c, xc, yc, w, h = line.split()
            w, h = float(w) * W, float(h) * H
            x, y = float(xc) * W - w / 2, float(yc) * H - h / 2
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": int(c),
                                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    cats = [{"id": int(k), "name": v} for k, v in names.items()]
    out_json.write_text(json.dumps({"images": images, "annotations": annotations, "categories": cats}))
    return ids


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data/VisDrone/VisDrone.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=None, help="par défaut : celle de l'entraînement")
    p.add_argument("--conf", type=float, default=0.001, help="0.001 = standard pour calculer le mAP")
    p.add_argument("--iou", type=float, default=0.7, help="seuil IoU du NMS")
    p.add_argument("--max-det", type=int, default=300, help="détections gardées au maximum par image")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    names = cfg["names"]
    img_dir = Path(cfg["path"]) / cfg[args.split]
    out = Path("resultats") / args.split / args.name
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    imgsz = args.imgsz or model.ckpt.get("train_args", {}).get("imgsz", 640)

    # 1) Évaluation Ultralytics (globale + par classe) et export des prédictions en JSON
    m = model.val(data=args.data, split=args.split, imgsz=imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det,
                  batch=args.batch, device=args.device, save_json=True, plots=True,
                  project=str(out.resolve()), name="ultralytics", exist_ok=True)
    par_classe = [{"classe": names[c], "precision": round(m.box.p[i], 4), "rappel": round(m.box.r[i], 4),
                   "mAP50": round(m.box.ap50[i], 4), "mAP50_95": round(m.box.ap[i], 4)}
                  for i, c in enumerate(m.box.ap_class_index)]
    with (out / "par_classe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(par_classe[0]))
        w.writeheader(); w.writerows(par_classe)

    # 2) mAP par taille d'objet avec pycocotools
    gt_json = out / "verite_terrain_coco.json"
    ids = ground_truth_coco(img_dir, names, gt_json)
    preds = json.loads((Path(m.save_dir) / "predictions.json").read_text())
    for d in preds:  # Ultralytics nomme les images par leur nom de fichier -> id numérique
        d["image_id"] = ids[str(d["image_id"])]
    pred_json = out / "predictions_coco.json"
    pred_json.write_text(json.dumps(preds))

    gt = COCO(str(gt_json))
    ev = COCOeval(gt, gt.loadRes(str(pred_json)), "bbox")
    ev.params.maxDets = [1, 100, 500]  # scènes denses : jusqu'à 500 détections par image
    ev.evaluate(); ev.accumulate(); ev.summarize()
    # stats[3..5] = mAP50-95 pour petits / moyens / grands objets
    ligne = {
        "nom": args.name, "split": args.split, "imgsz": imgsz, "conf": args.conf, "iou": args.iou, "max_det": args.max_det,
        "precision": round(m.box.mp, 4), "rappel": round(m.box.mr, 4),
        "mAP50": round(m.box.map50, 4), "mAP50_95": round(m.box.map, 4),
        "mAP_petits": round(ev.stats[3], 4), "mAP_moyens": round(ev.stats[4], 4),
        "mAP_grands": round(ev.stats[5], 4),
        "ms_par_image": round(m.speed["inference"], 1),
    }
    table = Path("resultats") / f"{args.split}.csv"
    nouveau = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            w.writeheader()
        w.writerow(ligne)
    print(f"\n[evaluate] {ligne}\n[evaluate] détails dans {out}/")


if __name__ == "__main__":
    main()
