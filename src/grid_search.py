# Fichier : src/grid_search.py
"""Lance une grille d'expériences dans MLflow pour comparer modèles et hyperparamètres."""

import os
import subprocess
import sys
from itertools import product

CONFIGS = [
    ("dummy", []),
    *[
        ("logistic_regression", ["--C", str(c), "--class-weight", w])
        for c, w in product([0.01, 0.1, 1.0, 10.0], ["None", "balanced"])
    ],
    *[
        ("random_forest", ["--n-estimators", str(n), "--max-depth", str(d)])
        for n, d in product([100, 200, 400], [4, 8, "none"])
    ],
    *[
        ("gradient_boosting", ["--n-estimators", str(n), "--max-depth", str(d)])
        for n, d in product([100, 200], [2, 3])
    ],
]


def main() -> None:
    print(f"Lancement de {len(CONFIGS)} runs...")
    env = {**os.environ, "LAUNCHED_BY": "grid_search"}
    for i, (model, args) in enumerate(CONFIGS, 1):
        cmd = [sys.executable, "-m", "src.train", "--model", model, *args]
        print(f"[{i}/{len(CONFIGS)}] {' '.join(cmd[1:])}", flush=True)
        subprocess.run(cmd, check=True, env=env)
    print("OK : tous les runs sont terminés.")


if __name__ == "__main__":
    main()
