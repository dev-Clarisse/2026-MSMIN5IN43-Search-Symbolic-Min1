"""Passage à l'échelle de CMA-ES : que se passe-t-il quand le réseau grossit ?

Pour chaque taille de couche cachée (8, 32, 128, 512) et chaque seed, on entraîne
CMA-ES avec le même budget de pas, puis on mesure :
  - le score de TEST (vérificateur : 100 épisodes neufs, récompense dense) ;
  - le temps d'entraînement ;
  - le pic de mémoire (tracemalloc, inclut les tableaux NumPy de cma).
Avec --diagonal, on utilise la covariance diagonale (sep-CMA, O(n)) pour comparer.

Exemples (depuis groupe-nograd/) :
    python experiments/cmaes_scaling.py --env CartPole-v1 --budget 50000 --seeds 0
    python experiments/cmaes_scaling.py --env LunarLander-v3
    python experiments/cmaes_scaling.py --env LunarLander-v3 --diagonal

Sorties, dans outputs/cmaes_scaling/<env>[_diag]/ :
    h<taille>_s<seed>.csv   courbe d'apprentissage
    h<taille>_s<seed>.npy   poids finaux
    summary.csv             une ligne par run
Un run dont les poids existent déjà n'est pas relancé (on peut interrompre et reprendre).
"""

from __future__ import annotations

import argparse
import csv
import time
import tracemalloc
from pathlib import Path

import numpy as np

from nograd.cmaes import CMAESConfig, train
from nograd.envs import env_dims
from nograd.policy import n_params
from nograd.verifier import append_final_score, verify

SUMMARY_COLUMNS = ["env", "diagonal", "hidden_size", "n_params", "seed", "steps_used",
                   "wall_time_s", "peak_mem_mb", "test_mean", "test_std"]


def run_one(env_id: str, hidden: int, seed: int, budget: int, diagonal: bool,
            out_dir: Path) -> list | None:
    """Entraîne et vérifie un run ; renvoie la ligne du résumé (None si déjà fait)."""
    weights = out_dir / f"h{hidden}_s{seed}.npy"
    if weights.exists():
        return None
    tracemalloc.start()
    t0 = time.perf_counter()
    result = train(env_id, budget, seed, hidden,
                   log_path=str(out_dir / f"h{hidden}_s{seed}.csv"),
                   config=CMAESConfig(diagonal=diagonal))
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.save(weights, result.params)

    verified = verify(result, env_id, hidden, budget)
    append_final_score("outputs/final_scores.csv", "cmaes_diag" if diagonal else "cmaes",
                       env_id, "dense", hidden, seed, result.steps_used, verified)
    n_in, n_out = env_dims(env_id)
    return [env_id, diagonal, hidden, n_params(n_in, hidden, n_out), seed, result.steps_used,
            round(wall, 2), round(peak / 1e6, 1), round(verified.test_mean, 2),
            round(verified.test_std, 2)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--hidden", type=int, nargs="+", default=[8, 32, 128, 512])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--budget", type=int, default=None,
                        help="pas d'environnement (défaut : 500 000 CartPole, 3 000 000 LunarLander)")
    parser.add_argument("--diagonal", action="store_true", help="covariance diagonale (sep-CMA)")
    args = parser.parse_args()

    budget = args.budget or (500_000 if args.env == "CartPole-v1" else 3_000_000)
    out_dir = Path("outputs/cmaes_scaling") / (args.env + ("_diag" if args.diagonal else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "summary.csv"
    if not summary.exists():
        with open(summary, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(SUMMARY_COLUMNS)

    for hidden in args.hidden:
        for seed in args.seeds:
            row = run_one(args.env, hidden, seed, budget, args.diagonal, out_dir)
            if row is None:
                print(f"h={hidden} seed={seed} : déjà fait, ignoré")
                continue
            with open(summary, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
            print(f"h={hidden:4d} n={row[3]:6d} seed={seed}  test={row[8]:8.1f}  "
                  f"temps={row[6]:7.1f}s  mémoire={row[7]:7.1f} Mo")


if __name__ == "__main__":
    main()