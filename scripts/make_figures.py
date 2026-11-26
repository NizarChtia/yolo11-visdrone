"""
Figures du README à partir des tableaux de results/ (aucun GPU ni dataset nécessaire).

Produit dans docs/figures/ :
  - map_par_taille.png : mAP50-95 sur le test pour petits, moyens et grands objets
  - courbes_val.png    : mAP50-95 de validation à chaque epoch, pour les 4 entraînements
  - map_par_classe.png : mAP50-95 sur le test pour chaque classe

Usage :
    python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RES, OUT = Path("results"), Path("docs/figures")
COUL = {"n640_base": "#9AA0A6", "n640_scratch": "#D0D3D6", "s640": "#E8762B", "n960": "#0F7C8C"}
NOMS = {"n640_base": "nano 640 px (référence)", "n640_scratch": "nano 640 px sans COCO",
        "s640": "small 640 px", "n960": "nano 960 px"}
ENCRE, GRIS = "#1F2328", "#5F6368"


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C8CBCF")
    ax.tick_params(colors=GRIS, length=0)
    ax.yaxis.grid(True, color="#ECEDEF", linewidth=1)
    ax.set_axisbelow(True)


def map_par_taille() -> None:
    t = pd.read_csv(RES / "test.csv").set_index("nom").loc[["n640_base", "s640", "n960"]]
    cols, labels = ["mAP_petits", "mAP_moyens", "mAP_grands"], ["petits\n(< 32 px)", "moyens", "grands\n(> 96 px)"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.26
    for i, nom in enumerate(t.index):
        xs = [k + (i - 1) * w for k in range(3)]
        bars = ax.bar(xs, t.loc[nom, cols], w - 0.03, color=COUL[nom], label=NOMS[nom])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{round(b.get_height() + 1e-9, 3):.3f}".replace(".", ","),
                    ha="center", fontsize=8.5, color=ENCRE)
    ax.set_xticks(range(3), labels, color=ENCRE)
    ax.set_ylabel("mAP50-95 (test)", color=GRIS)
    ax.set_title("Les petits objets restent le point dur ; la résolution 960 px aide le plus",
                 loc="left", fontsize=11.5, color=ENCRE)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "map_par_taille.png", dpi=160)
    plt.close(fig)


def courbes_val() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for nom in ["n640_scratch", "n640_base", "s640", "n960"]:
        df = pd.read_csv(RES / "training_curves" / f"{nom}.csv")
        df.columns = df.columns.str.strip()
        y = df["metrics/mAP50-95(B)"]
        ax.plot(df["epoch"], y, color=COUL[nom], lw=2, ls="--" if nom == "n640_scratch" else "-")
        ax.text(df["epoch"].iloc[-1] + 0.4, y.iloc[-1], f"{NOMS[nom]}  {y.iloc[-1]:.3f}".replace(".", ","),
                va="center", fontsize=8.5, color=ENCRE)
    ax.set_xlim(1, 41)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("epoch", color=GRIS)
    ax.set_ylabel("mAP50-95 (validation)", color=GRIS)
    ax.set_title("Le pré-entraînement COCO compte plus que tout le reste", loc="left", fontsize=11.5, color=ENCRE)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "courbes_val.png", dpi=160)
    plt.close(fig)


def map_par_classe() -> None:
    d = {n: pd.read_csv(RES / "per_class" / f"{n}.csv").set_index("classe")["mAP50_95"]
         for n in ["n640_base", "s640", "n960"]}
    order = d["n960"].sort_values().index
    fig, ax = plt.subplots(figsize=(8, 5.2))
    h = 0.26
    for i, nom in enumerate(d):
        ax.barh([k + (i - 1) * h for k in range(len(order))], d[nom].loc[order], h - 0.03,
                color=COUL[nom], label=NOMS[nom])
    ax.set_yticks(range(len(order)), order, color=ENCRE)
    ax.set_xlabel("mAP50-95 (test)", color=GRIS)
    ax.set_title("Voitures et bus bien reconnus ; vélos et groupes de personnes très mal",
                 loc="left", fontsize=11.5, color=ENCRE)
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color="#ECEDEF")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "map_par_classe.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    map_par_taille()
    courbes_val()
    map_par_classe()
    print(f"[figures] écrites dans {OUT}/")
