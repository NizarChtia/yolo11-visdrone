"""
Détecteur YOLO11 exporté en ONNX, sans PyTorch ni Ultralytics.

C'est le chemin « déploiement » du projet : seules numpy, OpenCV et ONNX Runtime
sont nécessaires, comme sur une carte embarquée. Le même traitement est réécrit en
JavaScript dans la démo web (docs/index.html).

Étapes :
  1. letterbox : redimensionne l'image en gardant ses proportions, puis complète
     avec du gris (114) pour obtenir un carré de la taille d'entrée du modèle ;
  2. inférence ONNX : sortie de forme (1, 4 + nb_classes, nb_ancres) ;
  3. décodage : pour chaque ancre, classe la plus probable et boîte (cx, cy, w, h) ;
  4. NMS par classe : supprime les doublons qui se recouvrent trop (IoU > seuil) ;
  5. retour aux coordonnées de l'image d'origine.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Image HxWx3 (RGB, uint8) -> tenseur (1, 3, size, size) float32 dans [0, 1]."""
    import cv2

    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    pad_x, pad_y = round((size - nw) / 2 - 0.1), round((size - nh) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), Letterbox(scale, pad_x, pad_y)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU entre une boîte (4,) et un tableau de boîtes (N, 4), format x1 y1 x2 y2."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float) -> np.ndarray:
    """NMS par classe. Renvoie les indices gardés, triés par score décroissant."""
    order = np.argsort(-scores)
    keep: list[int] = []
    for c in np.unique(classes):
        idx = order[classes[order] == c]
        while idx.size:
            i = idx[0]
            keep.append(int(i))
            if idx.size == 1:
                break
            rest = idx[1:]
            idx = rest[box_iou(boxes[i], boxes[rest]) <= iou_thr]
    keep_arr = np.array(keep, dtype=int)
    return keep_arr[np.argsort(-scores[keep_arr])] if keep_arr.size else keep_arr


def decode(output: np.ndarray, lb: Letterbox, image_wh: tuple[int, int],
           conf: float = 0.25, iou: float = 0.5, max_det: int = 300) -> dict[str, np.ndarray]:
    """Sortie brute (1, 4 + C, N) -> boîtes x1 y1 x2 y2 en pixels de l'image d'origine."""
    pred = output[0].T  # (N, 4 + C)
    cls_scores = pred[:, 4:]
    classes = cls_scores.argmax(1)
    scores = cls_scores[np.arange(len(pred)), classes]
    mask = scores >= conf
    pred, classes, scores = pred[mask], classes[mask], scores[mask]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale
    W, H = image_wh
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
    keep = nms(boxes, scores, classes, iou)[:max_det]
    return {"boxes": boxes[keep], "scores": scores[keep], "classes": classes[keep]}


class ONNXDetector:
    """Charge un modèle .onnx exporté par Ultralytics et détecte sur une image RGB."""

    def __init__(self, path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = list(ast.literal_eval(meta["names"]).values()) if "names" in meta else CLASSES

    def raw(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: tensor})[0]

    def __call__(self, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.5,
                 max_det: int = 300) -> dict[str, np.ndarray]:
        tensor, lb = letterbox(image_rgb, self.size)
        h, w = image_rgb.shape[:2]
        return decode(self.raw(tensor), lb, (w, h), conf, iou, max_det)
