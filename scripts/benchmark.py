"""
Mesure de la latence d'inférence des modèles ONNX sur la machine courante.

Pour chaque modèle : taille du fichier, latence du réseau seul (moyenne, médiane,
95e centile) et images par seconde. Quelques passages « à vide » sont faits avant
de mesurer, car les premiers sont toujours plus lents (allocation mémoire).

Les chiffres dépendent entièrement du matériel : ils servent à COMPARER des modèles
sur une même machine, pas à prédire la vitesse sur une carte embarquée.

Usage :
    python scripts/benchmark.py docs/models/n960.onnx
    python scripts/benchmark.py docs/models/*.onnx --runs 50 --threads 4 --out results/benchmark_cpu.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def bench(path: Path, runs: int, warmup: int, threads: int | None) -> dict:
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0]
    size = int(inp.shape[2])
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(warmup):
        s.run(None, {inp.name: x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {inp.name: x})
        t.append((time.perf_counter() - t0) * 1000)
    t = np.array(t)
    return {
        "modele": path.stem, "entree_px": size, "taille_Mo": round(path.stat().st_size / 1e6, 1),
        "ms_moyenne": round(t.mean(), 1), "ms_mediane": round(float(np.median(t)), 1),
        "ms_p95": round(float(np.percentile(t, 95)), 1), "images_par_s": round(1000 / t.mean(), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--threads", type=int, default=None, help="threads CPU (défaut : tous)")
    p.add_argument("--out", default=None, help="fichier CSV de sortie (facultatif)")
    args = p.parse_args()

    machine = f"{platform.processor() or platform.machine()}, {args.threads or os.cpu_count()} threads"
    print(f"[benchmark] ONNX Runtime {ort.__version__} sur CPU ({machine})")
    rows = [bench(Path(m), args.runs, args.warmup, args.threads) for m in args.models]
    for r in rows:
        print("  " + " | ".join(f"{k} {v}" for k, v in r.items()))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=[*rows[0], "machine"])
            w.writeheader()
            w.writerows({**r, "machine": machine} for r in rows)
        print(f"[benchmark] écrit dans {args.out}")


if __name__ == "__main__":
    main()
