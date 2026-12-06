"""Lancer UN entraînement depuis le terminal, et sauvegarder les poids obtenus.

Exemples (depuis groupe-nograd/) :
    python -m nograd.train --method ga --env CartPole-v1 --budget 200000 --save outputs/ga_cartpole.npy
    python -m nograd.train --method ga --env LunarLander-v3 --budget 3000000 --seed 1 \\
        --log outputs/curves/ga_lunar_s1.csv --save outputs/ga_lunar_s1.npy
    python -m nograd.demo --params outputs/ga_cartpole.npy      # regarder l'agent jouer

Pour brancher une nouvelle méthode (CMA-ES, PPO...), ajouter UNE ligne dans
`METHODS` : son nom -> sa fonction `train` (signature commune, CONVENTIONS.md §4).

Le score affiché à la fin est un APERÇU (10 épisodes de test, récompense dense) ;
les scores officiels du projet viennent du vérificateur (verifier.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np

from nograd import baselines, cmaes, ga, ppo_baseline
from nograd.envs import DEFAULT_HIDDEN, REWARD_MODES, env_dims, make_env
from nograd.evaluate import VERIFIER_SEED_START, run_episode
from nograd.policy import MLPPolicy
from nograd.training import TrainResult

# nom de la méthode -> fonction train(env_id, budget_steps, seed, hidden_size, reward_mode, log_path)
METHODS: dict[str, Callable[..., TrainResult]] = {
    "ga": ga.train,
    "cmaes": cmaes.train,
    "ppo": ppo_baseline.train,
    "random": baselines.train,  # réseau aléatoire non entraîné (0 pas)
}


def preview_score(params: np.ndarray, env_id: str, hidden_size: int, n_episodes: int = 10) -> float:
    """Score moyen (récompense dense) sur des épisodes jamais vus à l'entraînement."""
    n_in, n_out = env_dims(env_id)
    policy = MLPPolicy(params, n_in, hidden_size, n_out)
    env = make_env(env_id, "dense")
    try:
        scores = [run_episode(policy, env, VERIFIER_SEED_START + i)[0] for i in range(n_episodes)]
    finally:
        env.close()
    return float(np.mean(scores))


def main(argv: list[str] | None = None) -> TrainResult:
    parser = argparse.ArgumentParser(description="Entraîner un réseau NoGrad.")
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--budget", type=int, default=200_000, help="budget en pas d'environnement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=None,
                        help="taille de la couche cachée (défaut : 16 CartPole, 32 LunarLander)")
    parser.add_argument("--reward-mode", default="dense", choices=REWARD_MODES)
    parser.add_argument("--log", default=None, help="CSV de la courbe d'apprentissage")
    parser.add_argument("--save", default=None, help="fichier .npy où sauvegarder les poids")
    args = parser.parse_args(argv)

    hidden = args.hidden or DEFAULT_HIDDEN.get(args.env)
    if hidden is None:
        parser.error(f"pas de taille cachée par défaut pour {args.env} : préciser --hidden")

    print(f"Entraînement {args.method} sur {args.env} (h={hidden}, mode {args.reward_mode}, "
          f"budget {args.budget:,} pas, seed {args.seed})...")
    result = METHODS[args.method](args.env, args.budget, args.seed, hidden,
                                  args.reward_mode, args.log)
    print(f"terminé : {result.steps_used:,} pas en {result.wall_time_s:.1f} s")
    print(f"aperçu sur 10 épisodes de test : {preview_score(result.params, args.env, hidden):.1f}")

    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, result.params)
        print(f"poids sauvegardés dans {path} -> python -m nograd.demo --env {args.env} --params {path}")
    return result


if __name__ == "__main__":
    main()
