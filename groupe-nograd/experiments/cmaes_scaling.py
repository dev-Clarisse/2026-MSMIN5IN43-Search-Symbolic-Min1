"""Passage à l'échelle de CMA-ES : que se passe-t-il quand le réseau grossit ?

Pour chaque taille de couche cachée (8, 32, 128, 512) et chaque seed, on entraîne
CMA-ES avec le même budget de pas, puis on mesure :
  - le score de TEST (vérificateur : 100 épisodes neufs, récompense dense) ;
  - le temps d'entraînement ;
  - le pic de mémoire du processus (ru_maxrss, Linux/macOS ; vide sous Windows).
Avec --diagonal, on utilise la covariance diagonale (sep-CMA, O(n)) pour comparer.

Chaque run tourne dans un processus neuf : le pic de mémoire mesuré est donc
celui de ce run seul. --workers fixe le nombre de runs en parallèle.

Exemples (depuis groupe-nograd/) :
    python experiments/cmaes_scaling.py --env CartPole-v1 --budget 50000 --seeds 0
    python experiments/cmaes_scaling.py --env LunarLander-v3 --workers 4
    python experiments/cmaes_scaling.py --env LunarLander-v3 --diagonal --workers 8

Sorties, dans outputs/cmaes_scaling/<env>[_diag]/ :
    h<taille>_s<seed>.csv   courbe d'apprentissage
    h<taille>_s<seed>.npy   poids finaux
    summary.csv             une ligne par run
Un run dont les poids existent déjà n'est pas relancé (on peut interrompre et reprendre).
"""

from __future__ import annotations

import os

# Un seul thread de calcul par run : avec plusieurs runs en parallèle, les threads
# de NumPy se gêneraient entre eux. À fixer AVANT d'importer NumPy.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from nograd.cmaes import CMAESConfig, train
from nograd.envs import env_dims
from nograd.policy import n_params
from nograd.verifier import append_final_score, verify

SUMMARY_COLUMNS = ["env", "diagonal", "hidden_size", "n_params", "seed", "steps_used",
                   "wall_time_s", "peak_mem_mb", "test_mean", "test_std"]


def peak_memory_mb() -> float:
    """Pic de mémoire résidente du processus courant, en Mo (NaN si non disponible)."""
    try:
        import resource
    except ImportError:  # Windows
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # macOS : octets ; Linux : Ko


def run_one(task: tuple) -> tuple:
    """Entraîne et vérifie un run (dans un processus neuf) ; renvoie (ligne, scores vérifiés)."""
    env_id, hidden, seed, budget, diagonal, out_dir = task
    out_dir = Path(out_dir)
    t0 = time.perf_counter()
    result = train(env_id, budget, seed, hidden,
                   log_path=str(out_dir / f"h{hidden}_s{seed}.csv"),
                   config=CMAESConfig(diagonal=diagonal))
    wall = time.perf_counter() - t0
    peak = peak_memory_mb()
    np.save(out_dir / f"h{hidden}_s{seed}.npy", result.params)

    verified = verify(result, env_id, hidden, budget)
    n_in, n_out = env_dims(env_id)
    row = [env_id, diagonal, hidden, n_params(n_in, hidden, n_out), seed, result.steps_used,
           round(wall, 2), round(peak, 1), round(verified.test_mean, 2),
           round(verified.test_std, 2)]
    return row, verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--hidden", type=int, nargs="+", default=[8, 32, 128, 512])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--budget", type=int, default=None,
                        help="pas d'environnement (défaut : 500 000 CartPole, 3 000 000 LunarLander)")
    parser.add_argument("--diagonal", action="store_true", help="covariance diagonale (sep-CMA)")
    parser.add_argument("--workers", type=int, default=1, help="runs en parallèle")
    args = parser.parse_args()

    budget = args.budget or (500_000 if args.env == "CartPole-v1" else 3_000_000)
    out_dir = Path("outputs/cmaes_scaling") / (args.env + ("_diag" if args.diagonal else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "summary.csv"
    if not summary.exists():
        with open(summary, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(SUMMARY_COLUMNS)

    # Les plus gros réseaux d'abord : ce sont les plus longs.
    tasks = []
    for hidden in sorted(args.hidden, reverse=True):
        for seed in args.seeds:
            if (out_dir / f"h{hidden}_s{seed}.npy").exists():
                print(f"h={hidden} seed={seed} : déjà fait, ignoré")
            else:
                tasks.append((args.env, hidden, seed, budget, args.diagonal, str(out_dir)))

    # maxtasksperchild=1 : un processus neuf par run, pour un pic de mémoire propre à ce run.
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
        for row, verified in pool.imap_unordered(run_one, tasks):
            # Seul le processus principal écrit les CSV : pas d'écritures concurrentes.
            with open(summary, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
            append_final_score("outputs/final_scores.csv",
                               "cmaes_diag" if args.diagonal else "cmaes",
                               args.env, "dense", row[2], row[4], row[5], verified)
            print(f"h={row[2]:4d} n={row[3]:6d} seed={row[4]}  test={row[8]:8.1f}  "
                  f"temps={row[6]:7.1f}s  mémoire={row[7]:7.1f} Mo", flush=True)


if __name__ == "__main__":
    main()