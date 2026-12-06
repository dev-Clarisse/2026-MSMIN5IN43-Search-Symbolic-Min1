"""Baselines simples, pour situer les scores des trois méthodes.

- `train(...)` (méthode "random") : un réseau aux poids ALÉATOIRES, jamais
  entraîné (0 pas consommé). Même format de poids que les autres méthodes, donc
  même vérificateur. Répond à la question « que vaut le réseau avant tout
  apprentissage ? ».
- `random_action_returns(...)` : un agent qui tire ses actions au hasard,
  sans réseau. C'est le « plancher » habituel cité dans la littérature.
- `cartpole_rule_params(...)` : une règle écrite à la main pour CartPole,
  « pousser le chariot du côté où le bâton tombe », encodée dans notre MLP.
  Elle tient déjà 500/500 : CartPole est trop facile pour départager les
  méthodes, d'où l'intérêt de LunarLander.
"""

from __future__ import annotations

import numpy as np

from nograd.envs import env_dims, make_env
from nograd.evaluate import VERIFIER_SEED_START
from nograd.policy import flatten, init_params
from nograd.training import CurveLogger, TrainResult


def train(
    env_id: str,
    budget_steps: int,
    seed: int,
    hidden_size: int,
    reward_mode: str = "dense",
    log_path: str | None = None,
) -> TrainResult:
    """Réseau aléatoire non entraîné (signature commune, CONVENTIONS.md §4).

    Mêmes poids initiaux que ceux d'où partent le GA et CMA-ES pour cette seed
    (`init_params` avec `default_rng(seed)`). `budget_steps` est ignoré : 0 pas.
    """
    n_in, n_out = env_dims(env_id)
    with CurveLogger(log_path, "random", env_id, reward_mode, hidden_size, seed) as logger:
        params = init_params(n_in, hidden_size, n_out, np.random.default_rng(seed))
        return TrainResult(params=params, steps_used=0, wall_time_s=logger.elapsed())


def random_action_returns(env_id: str, n_episodes: int = 100,
                          first_seed: int = VERIFIER_SEED_START) -> list[float]:
    """Scores (récompense dense) d'un agent qui joue des actions uniformément au hasard.

    Par défaut sur les mêmes épisodes que le vérificateur (graines 10 000 à
    10 099) : les scores sont directement comparables aux scores de test.
    """
    env = make_env(env_id, "dense")
    try:
        scores = []
        for i in range(n_episodes):
            env.reset(seed=first_seed + i)
            env.action_space.seed(first_seed + i)
            total, done = 0.0, False
            while not done:
                _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                total += float(reward)
                done = terminated or truncated
            scores.append(total)
    finally:
        env.close()
    return scores


def cartpole_rule_params(hidden_size: int = 16, theta_dot_weight: float = 0.5) -> np.ndarray:
    """Règle à la main pour CartPole, sous forme de poids de notre MLP 4-h-2.

    Règle : pousser à droite (action 1) si  angle + 0.5 x vitesse_angulaire > 0,
    c'est-à-dire si le bâton penche, ou est en train de tomber, vers la droite.

    Encodage : le 1er neurone caché calcule tanh(angle + 0.5 x vitesse_angulaire),
    qui a le même signe ; la sortie 1 vaut ce neurone, la sortie 0 vaut 0.
    argmax choisit donc 1 exactement quand la règle le dit. Les autres neurones
    cachés sont inutilisés (poids nuls).
    Observation CartPole : [position, vitesse, angle, vitesse angulaire].
    """
    W1 = np.zeros((4, hidden_size))
    W1[2, 0], W1[3, 0] = 1.0, theta_dot_weight
    W2 = np.zeros((hidden_size, 2))
    W2[0, 1] = 1.0
    return flatten(W1, np.zeros(hidden_size), W2, np.zeros(2))
