"""Réglage de l'algorithme génétique : grille « configurations × seeds ».

Chaque run est entraîné avec le même budget de pas, puis mesuré sur 100
épisodes de test (graines 10 000 à 10 099, récompense dense). On compare les
configurations sur ce score de TEST, jamais sur le score d'entraînement.

Exemples (depuis groupe-nograd/) :
    python experiments/ga_tuning.py --configs base reeval_10x20
    python experiments/ga_tuning.py --configs ep10 ep20 --seeds 0 1 2 --workers 6
    python experiments/ga_tuning.py --list          # configurations disponibles

Sorties, dans outputs/ga_tuning/<env>/ :
    <config>/s<seed>.csv    courbe d'apprentissage
    <config>/s<seed>.npy    poids finaux
    summary.csv             une ligne par run (score de test, temps...)
Un run dont les poids existent déjà n'est pas relancé : on peut interrompre
le script puis le relancer, il reprend là où il en était.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nograd.envs import DEFAULT_HIDDEN, env_dims, make_env
from nograd.evaluate import VERIFIER_SEED_START, run_episode
from nograd.ga import GAConfig, train
from nograd.policy import MLPPolicy

# Nom -> configuration du GA. On ne fait varier qu'UN paramètre à la fois par
# rapport à "base", pour savoir à quoi attribuer une différence.
CONFIGS: dict[str, GAConfig] = {
    "base": GAConfig(),
    "reeval_10x20": GAConfig(elite_candidates=10, elite_reeval_episodes=20),
    "ep10": GAConfig(n_episodes=10),
    "ep20": GAConfig(n_episodes=20),
    "sigma0.05": GAConfig(sigma=0.05),
    "sigma0.2": GAConfig(sigma=0.2),
    "pop100": GAConfig(pop_size=100, n_parents=20),
    "cross0.5": GAConfig(crossover_rate=0.5),
}

SUMMARY_COLUMNS = ["config", "env", "hidden_size", "seed", "budget", "steps_used",
                   "wall_time_s", "test_mean", "test_std", "success_rate", "n_test_episodes"]
SUCCESS = {"CartPole-v1": 500.0, "LunarLander-v3": 200.0}
N_TEST = 100


def test_scores(params: np.ndarray, env_id: str, hidden: int) -> list[float]:
    """Scores (récompense dense) sur les 100 épisodes de test, jamais vus à l'entraînement."""
    n_in, n_out = env_dims(env_id)
    policy = MLPPolicy(params, n_in, hidden, n_out)
    env = make_env(env_id, "dense")
    try:
        return [run_episode(policy, env, VERIFIER_SEED_START + i)[0] for i in range(N_TEST)]
    finally:
        env.close()


def run_one(config_name: str, seed: int, env_id: str, budget: int, out_dir: str) -> dict:
    """Un run complet : entraînement, sauvegarde, mesure sur les épisodes de test."""
    hidden = DEFAULT_HIDDEN[env_id]
    run_dir = Path(out_dir) / config_name
    run_dir.mkdir(parents=True, exist_ok=True)
    result = train(env_id, budget, seed, hidden, "dense",
                   log_path=str(run_dir / f"s{seed}.csv"), config=CONFIGS[config_name])
    np.save(run_dir / f"s{seed}.npy", result.params)
    scores = test_scores(result.params, env_id, hidden)
    return {
        "config": config_name, "env": env_id, "hidden_size": hidden, "seed": seed,
        "budget": budget, "steps_used": result.steps_used,
        "wall_time_s": round(result.wall_time_s, 1),
        "test_mean": round(float(np.mean(scores)), 2),
        "test_std": round(float(np.std(scores)), 2),
        "success_rate": round(float(np.mean([s >= SUCCESS[env_id] for s in scores])), 3),
        "n_test_episodes": N_TEST,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Grille de réglage du GA.")
    parser.add_argument("--configs", nargs="+", default=["base"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--env", default="LunarLander-v3")
    parser.add_argument("--budget", type=int, default=3_000_000)
    parser.add_argument("--workers", type=int, default=10, help="runs en parallèle (<= nb de cœurs)")
    parser.add_argument("--list", action="store_true", help="afficher les configurations et quitter")
    args = parser.parse_args()

    if args.list:
        for name, config in CONFIGS.items():
            print(f"{name:14s} {config}")
        return
    unknown = set(args.configs) - set(CONFIGS)
    if unknown:
        parser.error(f"configurations inconnues : {sorted(unknown)} (voir --list)")

    out_dir = Path("outputs/ga_tuning") / args.env
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "summary.csv"
    todo = [(c, s) for c in args.configs for s in args.seeds
            if not (out_dir / c / f"s{s}.npy").exists()]
    print(f"{len(todo)} run(s) à lancer sur {args.env} ({args.budget:,} pas chacun), "
          f"{args.workers} en parallèle...")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, c, s, args.env, args.budget, str(out_dir)) for c, s in todo]
        for future in futures:
            row = future.result()
            new_file = not summary.exists()
            with open(summary, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            print(f"  {row['config']:14s} seed {row['seed']} : test {row['test_mean']:7.1f} "
                  f"± {row['test_std']:5.1f}  réussis {row['success_rate']:.0%}  ({row['wall_time_s']} s)")

    # Récapitulatif par configuration (tous les runs présents dans summary.csv).
    with open(summary, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("\nconfiguration    runs  test moyen (± entre seeds)  réussite moyenne")
    for name in args.configs:
        means = [float(r["test_mean"]) for r in rows if r["config"] == name]
        succ = [float(r["success_rate"]) for r in rows if r["config"] == name]
        if means:
            print(f"{name:16s} {len(means):4d}  {np.mean(means):8.1f} ± {np.std(means):5.1f}"
                  f"           {np.mean(succ):.0%}")


if __name__ == "__main__":
    main()
