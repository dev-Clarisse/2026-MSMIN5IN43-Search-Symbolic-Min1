"""Fitness et budget de pas d'environnement (voir CONVENTIONS.md, sections 4 à 6).

- `evaluate(...)` : la fitness d'un vecteur de poids = récompense moyenne reçue
  sur `n_episodes` épisodes, et le nombre de pas d'environnement consommés.
- `StepBudget` : le compteur de budget partagé par une exécution d'algorithme.
  Chaque appel à `env.step()` est décompté AVANT d'être exécuté : le budget
  n'est donc jamais dépassé, pas même d'un pas.

Utilisation type dans un algorithme (GA, CMA-ES) :

    budget = StepBudget(budget_steps)
    try:
        while True:
            for individu in population:
                score, _ = evaluate(individu, env_id, hidden, seed=graine_gen, budget=budget)
            ...
    except BudgetExhausted:
        pass                      # budget épuisé : on renvoie le meilleur trouvé
    steps_used = budget.used      # toujours <= budget_steps
"""

from __future__ import annotations

from typing import NamedTuple

import gymnasium as gym
import numpy as np

from nograd.envs import env_dims, make_env
from nograd.policy import MLPPolicy

# Les graines d'épisode >= 10 000 sont réservées au vérificateur (CONVENTIONS.md, section 6).
VERIFIER_SEED_START = 10_000


class BudgetExhausted(Exception):
    """Levée quand l'algorithme veut faire un pas alors que le budget est épuisé."""


class StepBudget:
    """Compte les pas d'environnement consommés par une exécution d'algorithme."""

    def __init__(self, total: int) -> None:
        if total < 1:
            raise ValueError(f"le budget doit être >= 1 pas, reçu {total}")
        self.total = int(total)
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.total - self.used

    @property
    def exhausted(self) -> bool:
        return self.used >= self.total

    def consume(self, n: int = 1) -> None:
        """Réserve `n` pas ; lève BudgetExhausted (sans rien consommer) s'il n'en reste pas assez."""
        if self.used + n > self.total:
            raise BudgetExhausted(f"budget de {self.total} pas épuisé")
        self.used += n


class EvalResult(NamedTuple):
    """Résultat d'une évaluation ; se déballe comme un tuple : `score, steps = evaluate(...)`."""

    score: float  # récompense moyenne reçue par épisode (selon le reward_mode)
    steps: int    # pas d'environnement consommés par cette évaluation


def episode_seeds(seed: int, n_episodes: int) -> list[int]:
    """Graines d'environnement des `n_episodes` épisodes, dérivées de `seed`.

    Toujours < 10 000 : jamais celles du vérificateur. Même `seed` -> mêmes
    épisodes : c'est ce qui permet de comparer équitablement les individus
    d'une même génération (ils jouent exactement les mêmes parties).
    """
    rng = np.random.default_rng(seed)
    return [int(s) for s in rng.integers(0, VERIFIER_SEED_START, size=n_episodes)]


def run_episode(policy: MLPPolicy, env: gym.Env, seed: int,
                budget: StepBudget | None = None) -> tuple[float, int]:
    """Joue un épisode complet ; renvoie (somme des récompenses reçues, nombre de pas)."""
    obs, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    while not done:
        if budget is not None:
            budget.consume(1)  # décompté AVANT le pas : on ne dépasse jamais le budget
        obs, reward, terminated, truncated, _ = env.step(policy.act(obs))
        total += float(reward)
        steps += 1
        done = terminated or truncated
    return total, steps


def evaluate(
    params: np.ndarray,
    env_id: str,
    hidden_size: int,
    n_episodes: int = 5,
    seed: int = 0,
    reward_mode: str = "dense",
    budget: StepBudget | None = None,
) -> EvalResult:
    """Fitness d'un vecteur de poids : récompense moyenne sur `n_episodes` épisodes.

    Si `budget` est fourni, chaque pas y est décompté, et BudgetExhausted est
    levée dès qu'il est épuisé (l'évaluation en cours est alors abandonnée).
    """
    if n_episodes < 1:
        raise ValueError(f"n_episodes doit être >= 1, reçu {n_episodes}")
    n_in, n_out = env_dims(env_id)
    policy = MLPPolicy(params, n_in, hidden_size, n_out)  # vérifie la taille du vecteur
    env = make_env(env_id, reward_mode)
    try:
        scores, total_steps = [], 0
        for ep_seed in episode_seeds(seed, n_episodes):
            score, steps = run_episode(policy, env, ep_seed, budget)
            scores.append(score)
            total_steps += steps
    finally:
        env.close()
    return EvalResult(float(np.mean(scores)), total_steps)
