# Raccourcis. Les étapes marquées GPU se lancent normalement sur Colab (notebooks/).
PY ?= python

.PHONY: install install-deploy data explore coco train-all evaluate-all summary figures export benchmark predict test lint demo

install:          ## tout installer (entraînement + inférence)
	$(PY) -m pip install -r requirements.txt

install-deploy:   ## inférence seule, sans PyTorch
	$(PY) -m pip install -r requirements-deploy.txt

data:             ## décompresser et convertir VisDrone (archives dans data/zips/)
	$(PY) scripts/prepare_data.py

explore:          ## statistiques et figures sur les données
	$(PY) scripts/explore_data.py

coco:             ## le modèle COCO avant fine-tuning, sur quelques images
	$(PY) scripts/demo_coco.py

train-all:        ## les 4 entraînements du projet (GPU)
	$(PY) scripts/train.py --name n640_base    --model yolo11n.pt   --imgsz 640 --epochs 30
	$(PY) scripts/train.py --name n640_scratch --model yolo11n.yaml --imgsz 640 --epochs 30
	$(PY) scripts/train.py --name n960         --model yolo11n.pt   --imgsz 960 --epochs 30 --batch 8
	$(PY) scripts/train.py --name s640         --model yolo11s.pt   --imgsz 640 --epochs 30

evaluate-all:     ## test final des 3 modèles retenus (GPU)
	$(PY) scripts/evaluate.py --weights weights/n640_base.pt --name n640_base
	$(PY) scripts/evaluate.py --weights weights/n960.pt      --name n960
	$(PY) scripts/evaluate.py --weights weights/s640.pt      --name s640

summary:          ## tableau de tous les entraînements trouvés dans runs/
	$(PY) scripts/summarize_runs.py

figures:          ## figures du README à partir de results/
	$(PY) scripts/make_figures.py

export:           ## .pt -> .onnx
	$(PY) scripts/export.py --weights weights/n960.pt

benchmark:        ## latence CPU du modèle ONNX
	$(PY) scripts/benchmark.py docs/models/n960.onnx

predict:          ## make predict SRC=ma_photo.jpg
	$(PY) scripts/predict.py $(SRC) --labels

test:
	$(PY) -m pytest -q

lint:
	ruff check scripts tests

demo:             ## démo web sur http://localhost:8000
	$(PY) -m http.server 8000 -d docs
