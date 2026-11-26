"""
Résumé de TOUS les entraînements trouvés dans runs/ (aucun GPU nécessaire).

Pourquoi : train.py n'ajoute une ligne à resultats/experiences.csv qu'à la FIN d'un
entraînement mené sans interruption. Un run coupé (limite Colab, déconnexion, reprise
avec resume) n'a donc pas de ligne. Ce script relit le results.csv de chaque dossier
de runs/ et reconstruit le tableau comparatif.

Pour chaque run :
  - epochs_faites / epochs_prevues : un run coupé a faites < prévues ;
  - meilleure_epoch : celle qui a le plus haut mAP50-95 en validation (c'est elle que
    contient weights/best.pt) ;
  - les scores de validation à cette epoch ;
  - duree_min : temps d'entraînement cumulé écrit par Ultralytics.

Usage (depuis le dossier du projet) :
    python scripts/summarize_runs.py
    python scripts/summarize_runs.py --runs runs --out resultats/resume_runs.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml


def resume_un_run(run: Path) -> dict | None:
    csv = run / "results.csv"
    if not csv.exists():
        return None
    res = pd.read_csv(csv)
    res.columns = res.columns.str.strip()
    if res.empty:
        return None

    args = {}
    if (run / "args.yaml").exists():
        args = yaml.safe_load((run / "args.yaml").read_text()) or {}

    best = res.loc[res["metrics/mAP50-95(B)"].idxmax()]
    prevues = args.get("epochs")
    faites = len(res)
    return {
        "nom": run.name,
        "modele": Path(str(args.get("model", "?"))).name,
        "imgsz": args.get("imgsz", "?"),
        "epochs_faites": faites,
        "epochs_prevues": prevues if prevues is not None else "?",
        "complet": "oui" if prevues is not None and faites >= prevues else "non (interrompu ?)",
        "meilleure_epoch": int(best["epoch"]),
        "val_precision": round(best["metrics/precision(B)"], 4),
        "val_rappel": round(best["metrics/recall(B)"], 4),
        "val_mAP50": round(best["metrics/mAP50(B)"], 4),
        "val_mAP50_95": round(best["metrics/mAP50-95(B)"], 4),
        "duree_min": round(res["time"].iloc[-1] / 60, 1) if "time" in res else "?",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="resultats/resume_runs.csv")
    args = p.parse_args()

    lignes = [r for d in sorted(Path(args.runs).iterdir()) if d.is_dir()
              if (r := resume_un_run(d)) is not None]
    if not lignes:
        raise SystemExit(f"Aucun results.csv trouvé dans {args.runs}/")
    table = pd.DataFrame(lignes).sort_values("val_mAP50_95", ascending=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    print(f"\n[summarize] tableau écrit dans {args.out}")


if __name__ == "__main__":
    main()
