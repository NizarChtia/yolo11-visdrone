# Poids entraînés

Trois modèles YOLO11 fine-tunés sur VisDrone2019-DET (30 epochs, seed 0, GPU T4).
Scores sur le jeu de **test** (test-dev, 1 610 images).

| Fichier | Modèle | Entrée | Paramètres | mAP50-95 | mAP petits objets |
|---|---|---|---|---|---|
| `n640_base.pt` | YOLO11n | 640 px | 2,6 M | 0,137 | 0,054 |
| `n960.pt` | YOLO11n | 960 px | 2,6 M | **0,187** | **0,094** |
| `s640.pt` | YOLO11s | 640 px | 9,4 M | 0,179 | 0,084 |

La version ONNX de `n960.pt` (celle de la démo) est dans `docs/models/n960.onnx`.

```bash
# avec Ultralytics (PyTorch)
yolo predict model=weights/n960.pt source=photo.jpg imgsz=960
# sans PyTorch, avec ONNX Runtime
python scripts/predict.py photo.jpg --model docs/models/n960.onnx
```

Ces poids dérivent d'Ultralytics YOLO11 et sont distribués sous licence AGPL-3.0, comme le reste du dépôt.
