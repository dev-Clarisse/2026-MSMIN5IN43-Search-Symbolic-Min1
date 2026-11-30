"""Démo : faire jouer un réseau dans un environnement gymnasium.

Sans --params, le réseau a des poids aléatoires (ce qu'on obtient AVANT
entraînement). Avec --params, il charge un vecteur de poids sauvegardé
(np.save) par le GA, CMA-ES ou PPO converti : c'est la démo de soutenance.

Exemples (depuis groupe-nograd/, après `pip install -e .`) :
    python -m nograd.demo                                   # CartPole, réseaux aléatoires
    python -m nograd.demo --env LunarLander-v3 --episodes 3
    python -m nograd.demo --params outputs/cmaes_best.npy   # poids entraînés
    python -m nograd.demo --no-render                       # sans fenêtre (scores seuls)
"""

from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

from nograd.policy import MLPPolicy, init_params

# Tailles de couche cachée par défaut (CONVENTIONS.md, section 3).
DEFAULT_HIDDEN = {"CartPole-v1": 16, "LunarLander-v3": 32}


def run_episodes(
    env_id: str,
    params: np.ndarray | None,
    hidden_size: int,
    n_episodes: int,
    seed: int,
    render: bool,
) -> list[float]:
    """Joue `n_episodes` épisodes et renvoie le score (récompense dense) de chacun.

    Si `params` vaut None, chaque épisode utilise un nouveau réseau aléatoire
    (graines seed, seed+1, ...) ; sinon le même réseau joue tous les épisodes,
    sur des graines d'environnement différentes.
    """
    env = gym.make(env_id, render_mode="human" if render else None)
    n_in = env.observation_space.shape[0]
    n_out = env.action_space.n
    scores = []
    try:
        for ep in range(n_episodes):
            if params is None:
                weights = init_params(n_in, hidden_size, n_out, np.random.default_rng(seed + ep))
            else:
                weights = params
            policy = MLPPolicy(weights, n_in, hidden_size, n_out)
            obs, _ = env.reset(seed=seed + ep)
            total, done = 0.0, False
            while not done:
                obs, reward, terminated, truncated, _ = env.step(policy.act(obs))
                total += float(reward)
                done = terminated or truncated
            scores.append(total)
    finally:
        env.close()
    return scores


def main(argv: list[str] | None = None) -> list[float]:
    parser = argparse.ArgumentParser(description="Faire jouer un réseau NoGrad.")
    parser.add_argument("--env", default="CartPole-v1", help="identifiant gymnasium")
    parser.add_argument("--hidden", type=int, default=None,
                        help="taille de la couche cachée (défaut : 16 CartPole, 32 LunarLander)")
    parser.add_argument("--params", default=None, help="fichier .npy de poids entraînés")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-render", action="store_true", help="ne pas ouvrir de fenêtre")
    args = parser.parse_args(argv)

    hidden = args.hidden or DEFAULT_HIDDEN.get(args.env)
    if hidden is None:
        parser.error(f"pas de taille cachée par défaut pour {args.env} : préciser --hidden")
    params = np.load(args.params) if args.params else None

    scores = run_episodes(args.env, params, hidden, args.episodes, args.seed,
                          render=not args.no_render)
    origine = f"poids de {args.params}" if args.params else "réseau aléatoire"
    for ep, score in enumerate(scores):
        print(f"épisode {ep} ({origine}) : score {score:.1f}")
    print(f"moyenne sur {len(scores)} épisodes : {np.mean(scores):.1f}")
    return scores


if __name__ == "__main__":
    main()
