# Détection d'objets vus de drone avec YOLO11

[![ci](https://github.com/NizarChtia/yolo11-visdrone/actions/workflows/ci.yml/badge.svg)](https://github.com/NizarChtia/yolo11-visdrone/actions/workflows/ci.yml)
[![Licence AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-blue)](LICENSE)
[![Démo](https://img.shields.io/badge/démo-navigateur-0F7C8C)](https://nizarchtia.github.io/yolo11-visdrone/)

Un détecteur d'objets **YOLO11** adapté à la vue aérienne : piétons, deux-roues et véhicules vus d'un drone,
souvent à quelques dizaines de pixels. Le modèle retenu est un **nano** (2,6 M de paramètres), exporté en
**ONNX** et utilisable sans PyTorch, ce qui le rend adapté à l'embarqué.

**[Essayer la démo dans le navigateur](https://nizarchtia.github.io/yolo11-visdrone/)** : l'image est analysée
sur votre appareil, rien n'est envoyé à un serveur.

> *English summary — YOLO11 fine-tuned from COCO on VisDrone2019-DET (10 classes, drone imagery).
> Raising the input resolution from 640 to 960 px lifts test mAP50-95 from 0.137 to 0.187 and small-object
> mAP from 0.054 to 0.094 with the same 2.6 M-parameter nano model. The model is exported to ONNX and runs
> without PyTorch (Python script and in-browser demo). Student project, single seed per configuration.*

![mAP par taille d'objet](docs/figures/map_par_taille.png)

## Le problème

Un détecteur entraîné sur des photos du quotidien (le jeu **COCO**) voit mal depuis le ciel. Sur VisDrone,
**60 à 68 % des objets font moins de 32 × 32 pixels**, une image en contient 42 en médiane (jusqu'à 902),
et tout est vu de dessus. Appliqué tel quel à 4 images de validation, YOLO11 COCO trouve 63 objets là où
372 sont annotés ([results/coco_avant_finetuning.csv](results/coco_avant_finetuning.csv)).

![Taille des objets dans VisDrone](docs/figures/tailles.png)

La question du projet : **comment adapter un détecteur pré-entraîné à la vue de drone, et quels choix
améliorent les petits objets, à quel coût en calcul ?**

## La démarche

Quatre entraînements de 30 epochs sur VisDrone2019-DET (6 471 images d'entraînement, 548 de validation,
1 610 de test), mêmes réglages et même graine aléatoire, **un seul changement à la fois** par rapport à la
référence :

| Run | Changement | Ce qu'il mesure |
|---|---|---|
| `n640_base` | référence : YOLO11 nano, pré-entraîné COCO, images de 640 px | point de départ |
| `n640_scratch` | sans pré-entraînement (poids aléatoires) | l'apport de COCO |
| `n960` | images de 960 px | l'effet de la résolution sur les petits objets |
| `s640` | modèle small (9,4 M de paramètres) | l'effet de la taille du modèle |

Les modèles sont comparés sur la validation, puis testés **une seule fois** sur le jeu de test, avec le mAP
global, par classe et **par taille d'objet** (calculé avec pycocotools, qu'Ultralytics ne fournit pas).

## Résultats

Sur le jeu de test (VisDrone2019-DET test-dev) :

| Modèle | Entrée | Paramètres | mAP50 | mAP50-95 | Petits | Moyens | Grands | ms/image (T4) |
|---|---|---|---|---|---|---|---|---|
| nano (référence) | 640 px | 2,6 M | 0,252 | 0,137 | 0,054 | 0,221 | 0,348 | 3,1 |
| small | 640 px | 9,4 M | 0,316 | 0,179 | 0,084 | 0,278 | 0,399 | 5,3 |
| **nano** | **960 px** | **2,6 M** | **0,330** | **0,187** | **0,094** | **0,289** | **0,435** | 5,5 |

- **Le pré-entraînement COCO est le premier levier.** Sans lui, le mAP50-95 de validation plafonne à 0,093
  contre 0,164 avec.
- **La résolution aide plus que la taille du modèle.** À 960 px, le nano gagne 74 % sur les petits objets et
  dépasse le small, qui a 3,6 fois plus de paramètres.
- **Les classes fines restent difficiles** : vélos (0,046) et groupes de personnes (0,052) contre 0,459 pour
  les voitures.

![Courbes de validation](docs/figures/courbes_val.png)

![mAP par classe](docs/figures/map_par_classe.png)

Tous les chiffres viennent des fichiers de [results/](results/) : [test.csv](results/test.csv),
[runs_summary.csv](results/runs_summary.csv), [per_class/](results/per_class/),
[training_curves/](results/training_curves/).

## Pensé pour l'embarqué

Le modèle retenu, nano à 960 px, est exporté en **ONNX**, un format standard lu par les moteurs d'inférence
embarqués (ONNX Runtime, TensorRT, OpenVINO). L'inférence ne demande alors que numpy, OpenCV et ONNX Runtime :
[scripts/onnx_detector.py](scripts/onnx_detector.py) réécrit le pré-traitement, le décodage et la NMS sans
PyTorch. La démo web fait la même chose en JavaScript, et ses détections correspondent à celles de Python
(74 boîtes identiques sur 75 sur une image de test).

Latence du réseau seul sur un CPU x86 à 2 threads, avec [scripts/benchmark.py](scripts/benchmark.py) :

| Modèle | Entrée | Taille ONNX | Latence moyenne | Images/s |
|---|---|---|---|---|
| nano | 640 px | 10,7 Mo | 78 ms | 12,8 |
| nano | 960 px | 10,9 Mo | 183 ms | 5,5 |
| small | 640 px | 37,9 Mo | 216 ms | 4,6 |

Sur GPU T4, nano 960 et small 640 vont aussi vite (5,5 et 5,3 ms) ; sur CPU, le nano 960 est plus rapide et
3,5 fois plus léger. **Le meilleur compromis dépend donc du matériel cible.** Ces mesures servent à comparer
les modèles entre eux : le modèle n'a pas encore été mesuré sur une carte embarquée (Jetson, Raspberry Pi).

## Utilisation

```bash
git clone https://github.com/NizarChtia/yolo11-visdrone && cd yolo11-visdrone

# Inférence seule (sans PyTorch)
pip install -r requirements-deploy.txt
python scripts/predict.py ma_photo_aerienne.jpg --labels      # image, dossier ou vidéo
python scripts/benchmark.py docs/models/n960.onnx             # latence sur votre machine

# Démo web en local, sur http://localhost:8000
python -m http.server 8000 -d docs
```

`predict.py` écrit les images annotées et un `detections.csv` dans `sorties/predict/`. Le modèle a été
entraîné sur des vues aériennes : sur une photo prise au sol, les résultats n'ont pas de sens.

## Reproduire l'entraînement

Les entraînements ont été faits sur Google Colab (GPU T4, 73 à 124 minutes par run).
Le notebook [notebooks/entrainement_colab.ipynb](notebooks/entrainement_colab.ipynb) contient toutes les
commandes dans l'ordre. En local, avec un GPU :

```bash
pip install -r requirements.txt
make data          # décompresse les archives VisDrone de data/zips/ et convertit au format YOLO
make explore       # statistiques et figures sur les données
make train-all     # les 4 entraînements
make evaluate-all  # test final : mAP global, par classe, par taille, vitesse
make figures       # figures du README à partir de results/
```

Les archives VisDrone2019-DET (`train`, `val`, `test-dev`) se téléchargent depuis le
[dépôt officiel](https://github.com/VisDrone/VisDrone-Dataset). Les sorties brutes (`runs/`, `resultats/`)
ne sont pas versionnées ; les résultats retenus sont copiés dans `results/`.

## Organisation du dépôt

```
scripts/
  prepare_data.py     conversion des annotations VisDrone au format YOLO
  explore_data.py     classes, tailles et densité des objets
  demo_coco.py        le modèle COCO avant fine-tuning
  train.py            un entraînement = un appel, résumé dans resultats/experiences.csv
  summarize_runs.py   tableau de tous les runs, y compris ceux repris après une coupure
  evaluate.py         test final : mAP global, par classe, par taille d'objet, vitesse
  export.py           .pt -> .onnx
  onnx_detector.py    détecteur ONNX sans PyTorch (letterbox, décodage, NMS)
  predict.py          détection sur image, dossier ou vidéo
  benchmark.py        latence CPU des modèles ONNX
  make_figures.py     figures du README
notebooks/            commandes Colab dans l'ordre
weights/              poids entraînés (.pt) des 3 modèles testés
results/              tableaux de résultats (test, validation, par classe, courbes, benchmark)
docs/                 démo web (GitHub Pages), modèle ONNX et figures
tests/                tests unitaires (conversion des données, pré et post-traitement)
```

## Limites

- **Une seule graine aléatoire par configuration** : les écarts de quelques millièmes ne sont pas significatifs.
- **30 epochs seulement** : les courbes de validation montent encore à la fin.
- **Domaine étroit** : vues aériennes de villes chinoises, de jour. Ni nuit, ni pluie, ni autre altitude testées.
- **Pas de mesure sur matériel embarqué** : les latences ci-dessus viennent d'un GPU et d'un CPU de serveur.

## Suite

- Détection par **tuiles** (type SAHI) pour les petits objets, avec une étude d'ablation.
- **Suivi multi-objets** (ByteTrack) et désignation d'une cible par rapport au centre de l'image.
- Quantification **FP16 / INT8** et benchmark **TensorRT** sur Jetson.
- Trois graines par configuration, entraînements plus longs.

## Crédits et licence

- Données : **VisDrone2019-DET**, AISKYEYE, Tianjin University. P. Zhu *et al.*,
  « Detection and Tracking Meet Drones Challenge », *IEEE TPAMI* (arXiv:2001.06303). Les images ne sont pas redistribuées ici.
- Modèle : [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), licence AGPL-3.0.
- Démo : [ONNX Runtime Web](https://onnxruntime.ai/).

Les poids étant dérivés d'Ultralytics YOLO11, ce dépôt est distribué sous licence **AGPL-3.0** (voir
[LICENSE](LICENSE)). Projet étudiant, module « Apprentissage automatique et fouille de données ».
