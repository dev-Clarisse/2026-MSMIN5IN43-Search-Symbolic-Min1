"""Vérificateur indépendant

C'est la SEULE source des scores finaux annoncés. Il ne fait
pas confiance à la boucle d'entraînement :
  1. il refuse un run qui a consommé plus de pas que son budget ;
  2. il recompte lui-même le nombre de paramètres et refuse un vecteur de
     mauvaise taille ;
  3. il rejoue la politique sur 100 épisodes NEUFS (graines 10 000 à 10 099,
     jamais utilisées à l'entraînement), toujours en récompense dense
     d'origine : on veut savoir si l'agent réussit vraiment la tâche.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nograd.envs import env_dims, make_env
from nograd.evaluate import VERIFIER_SEED_START, run_episode
from nograd.policy import MLPPolicy, n_params
from nograd.training import TrainResult

N_TEST_EPISODES = 100

FINAL_COLUMNS = ["method", "env", "reward_mode", "hidden_size", "seed",
                 "steps_used", "test_mean", "test_std", "n_test_episodes"]


class VerificationError(Exception):
    """Le résultat d'entraînement ne respecte pas les règles : il est refusé."""


@dataclass
class VerifiedScore:
    test_mean: float
    test_std: float
    n_test_episodes: int
    scores: list[float]


def verify(
    result: TrainResult,
    env_id: str,
    hidden_size: int,
    budget_steps: int,
    n_episodes: int = N_TEST_EPISODES,
) -> VerifiedScore:
    """Vérifie un résultat d'entraînement et le ré-évalue sur les graines de test."""
    # 1. Le budget a-t-il été respecté ?
    if result.steps_used > budget_steps:
        raise VerificationError(
            f"budget dépassé : {result.steps_used} pas utilisés pour {budget_steps} autorisés"
        )
    # 2. Le vecteur a-t-il la bonne taille ? (on recompte nous-mêmes)
    n_in, n_out = env_dims(env_id)
    expected = n_params(n_in, hidden_size, n_out)
    params = np.asarray(result.params, dtype=np.float64)
    if params.shape != (expected,):
        raise VerificationError(
            f"vecteur de forme {params.shape}, attendu ({expected},) "
            f"pour un réseau {n_in}-{hidden_size}-{n_out}"
        )
    # 3. Ré-évaluation sur des épisodes jamais vus, récompense dense d'origine.
    policy = MLPPolicy(params, n_in, hidden_size, n_out)
    env = make_env(env_id, "dense")
    try:
        scores = [run_episode(policy, env, VERIFIER_SEED_START + i)[0]
                  for i in range(n_episodes)]
    finally:
        env.close()
    return VerifiedScore(float(np.mean(scores)), float(np.std(scores)), n_episodes, scores)


def append_final_score(
    path: str | Path,
    method: str,
    env_id: str,
    reward_mode: str,
    hidden_size: int,
    seed: int,
    steps_used: int,
    verified: VerifiedScore,
) -> None:
    """Ajoute une ligne à outputs/final_scores.csv (crée le fichier et l'en-tête si besoin)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(FINAL_COLUMNS)
        writer.writerow([method, env_id, reward_mode, hidden_size, seed, steps_used,
                         round(verified.test_mean, 3), round(verified.test_std, 3),
                         verified.n_test_episodes])