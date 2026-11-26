"""
Étape 2 - Exploration des données (analyse avant l'entraînement).

Produit dans resultats/exploration/ :
  - classes.png          : nombre d'objets par classe et par split
  - tailles.png          : distribution de la taille des objets (en pixels)
  - densite.png          : nombre d'objets par image
  - verification_*.jpg   : images avec les boîtes YOLO redessinées (contrôle de la conversion)
  - stats.csv / resume.txt : chiffres clés à citer dans le rapport

Tailles d'objets (définition standard COCO, sur l'aire de la boîte) :
  petit < 32x32 px  |  moyen entre 32x32 et 96x96 px  |  grand > 96x96 px

Usage :
    python scripts/explore_data.py
"""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image, ImageDraw

SPLITS = {"train": "VisDrone2019-DET-train",
          "val": "VisDrone2019-DET-val",
          "test": "VisDrone2019-DET-test-dev"}


def load_boxes(root: Path, names: dict) -> pd.DataFrame:
    rows = []
    for split, folder in SPLITS.items():
        for lab in sorted((root / folder / "labels").glob("*.txt")):
            w_img, h_img = Image.open(root / folder / "images" / f"{lab.stem}.jpg").size
            for line in lab.read_text().splitlines():
                c, xc, yc, w, h = line.split()
                wp, hp = float(w) * w_img, float(h) * h_img
                rows.append((split, lab.stem, names[int(c)], wp, hp, w_img, h_img))
    df = pd.DataFrame(rows, columns=["split", "image", "classe", "w_px", "h_px", "w_img", "h_img"])
    aire = df.w_px * df.h_px
    df["taille"] = pd.cut(aire, [0, 32**2, 96**2, float("inf")], labels=["petit", "moyen", "grand"])
    df["cote_px"] = aire ** 0.5
    return df


def draw_check(root: Path, names: dict, out: Path, n: int = 4, seed: int = 0) -> None:
    random.seed(seed)
    folder = root / SPLITS["train"]
    labs = random.sample(sorted((folder / "labels").glob("*.txt")), n)
    colors = ["red", "orange", "yellow", "lime", "cyan", "blue", "magenta", "white", "pink", "brown"]
    for lab in labs:
        img = Image.open(folder / "images" / f"{lab.stem}.jpg").convert("RGB")
        W, H = img.size
        d = ImageDraw.Draw(img)
        for line in lab.read_text().splitlines():
            c, xc, yc, w, h = line.split()
            c, xc, yc, w, h = int(c), float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            d.rectangle([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], outline=colors[c], width=2)
        img.save(out / f"verification_{lab.stem}.jpg", quality=90)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/VisDrone/VisDrone.yaml")
    p.add_argument("--out", default="resultats/exploration")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.data).read_text())
    root, names = Path(cfg["path"]), cfg["names"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[explore] lecture des annotations ...")
    df = load_boxes(root, names)
    df.to_csv(out / "boites.csv.gz", index=False)

    # 1) Objets par classe
    counts = df.groupby(["classe", "split"]).size().unstack("split")[list(SPLITS)]
    counts = counts.loc[counts["train"].sort_values(ascending=False).index]
    ax = counts.plot.bar(figsize=(10, 5), logy=True)
    ax.set_ylabel("nombre d'objets (échelle log)")
    ax.set_title("Objets par classe : déséquilibre fort")
    plt.tight_layout(); plt.savefig(out / "classes.png", dpi=150); plt.close()

    # 2) Taille des objets
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df[df.split == "train"].cote_px.clip(upper=200), bins=100)
    for s in (32, 96):
        ax.axvline(s, color="red", ls="--")
    ax.set_xlabel("taille de l'objet = racine de l'aire de la boîte (px)")
    ax.set_ylabel("nombre d'objets (train)")
    ax.set_title("Taille des objets : la majorité fait moins de 32 px")
    plt.tight_layout(); plt.savefig(out / "tailles.png", dpi=150); plt.close()

    # 3) Densité : objets par image
    per_img = df[df.split == "train"].groupby("image").size()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(per_img, bins=60)
    ax.set_xlabel("objets par image"); ax.set_ylabel("nombre d'images (train)")
    ax.set_title(f"Densité : médiane {per_img.median():.0f} objets par image")
    plt.tight_layout(); plt.savefig(out / "densite.png", dpi=150); plt.close()

    # 4) Vérification visuelle de la conversion
    draw_check(root, names, out)

    # 5) Chiffres clés
    taille_pct = (df.groupby("split").taille.value_counts(normalize=True).unstack()[["petit", "moyen", "grand"]] * 100).round(1)
    resolutions = df.drop_duplicates(["split", "image"]).groupby(["w_img", "h_img"]).size().sort_values(ascending=False).head(5)
    counts.to_csv(out / "stats.csv")
    resume = [
        "=== Objets par classe ===", counts.to_string(), "",
        "=== Répartition des tailles (% des objets) ===", taille_pct.to_string(), "",
        f"=== Objets par image (train) : moyenne {per_img.mean():.1f}, médiane {per_img.median():.0f}, max {per_img.max()} ===", "",
        "=== Résolutions d'image les plus fréquentes (tous splits) ===", resolutions.to_string(),
    ]
    (out / "resume.txt").write_text("\n".join(resume) + "\n")
    print("\n".join(resume))
    print(f"\n[explore] figures écrites dans {out}/")


if __name__ == "__main__":
    main()
