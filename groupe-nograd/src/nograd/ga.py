"""Algorithme génétique simple sur les poids du réseau (méthode (a) du sujet C3).

Inspiré de Such et al. 2017, « Deep Neuroevolution » (arXiv:1712.06567) :
  1. une population de `pop_size` vecteurs de poids ;
  2. chaque génération, tous les individus jouent les MÊMES épisodes
     (même graine) : on compare leur qualité, pas leur chance ;
  3. sélection par troncature : les `n_parents` meilleurs deviennent parents ;
  4. élitisme : les `n_elite` meilleurs passent tels quels à la génération suivante ;
  5. les autres enfants = un parent tiré au hasard (éventuellement croisé avec
     un second, si `crossover_rate` > 0) + une mutation gaussienne N(0, sigma²).

Le cœur (`evolve`) ne connaît pas gymnasium : il reçoit une fonction de fitness.
On peut ainsi le tester sur un problème jouet dont on connaît la solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from nograd.envs import env_dims
from nograd.evaluate import BudgetExhausted, StepBudget, evaluate
from nograd.policy import init_params
from nograd.training import CurveLogger, TrainResult


@dataclass
class GAConfig:
    pop_size: int = 50          # individus par génération
    n_parents: int = 10         # troncature : les 10 meilleurs se reproduisent
    n_elite: int = 1            # recopiés sans mutation
    sigma: float = 0.1          # écart-type de la mutation gaussienne
    crossover_rate: float = 0.0 # proba. de croisement uniforme (0 = pas de croisement, comme Such et al.)
    n_episodes: int = 5         # épisodes par évaluation d'un individu
    # Réévaluation de l'élite (Such et al. 2017) : les `elite_candidates` meilleurs
    # rejouent `elite_reeval_episodes` épisodes NOUVEAUX ; l'élite est choisie sur
    # la moyenne de tous leurs épisodes. 0 = désactivé (comportement d'origine).
    elite_candidates: int = 0
    elite_reeval_episodes: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.n_elite <= self.n_parents <= self.pop_size:
            raise ValueError("il faut 1 <= n_elite <= n_parents <= pop_size")
        if self.sigma <= 0:
            raise ValueError("sigma doit être > 0")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate doit être entre 0 et 1")
        if self.n_episodes < 1:
            raise ValueError("n_episodes doit être >= 1")
        if (self.elite_candidates > 0) != (self.elite_reeval_episodes > 0):
            raise ValueError("elite_candidates et elite_reeval_episodes vont ensemble : "
                             "tous deux > 0 (réévaluation) ou tous deux à 0")
        if self.elite_candidates and not self.n_elite <= self.elite_candidates <= self.pop_size:
            raise ValueError("il faut n_elite <= elite_candidates <= pop_size")

    @property
    def reevaluates_elite(self) -> bool:
        return self.elite_candidates > 0


# fitness(params, graine, n_episodes) -> score moyen ; peut lever BudgetExhausted
FitnessFn = Callable[[np.ndarray, int, int], float]


def _rank(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices triés par score décroissant ; égalités départagées au hasard
    (fréquentes en mode binary, où beaucoup d'individus ont 0)."""
    return np.lexsort((rng.random(scores.size), -scores))


def evolve(
    fitness: FitnessFn,
    initial_population: list[np.ndarray],
    config: GAConfig,
    rng: np.random.Generator,
    on_generation: Callable[[int, float], None] | None = None,
    max_generations: int | None = None,
) -> np.ndarray:
    """Fait évoluer la population jusqu'à épuisement du budget (ou `max_generations`).

    Renvoie l'élite de la dernière génération ENTIÈREMENT évaluée (si le budget
    s'épuise au milieu d'une génération, cette génération incomplète est ignorée).
    `on_generation(numero, score_de_l_elite)` est appelée après chaque génération
    (avec réévaluation, c'est le score moyen de l'élite sur TOUS ses épisodes).
    """
    population = [np.asarray(p, dtype=np.float64) for p in initial_population]
    if len(population) != config.pop_size:
        raise ValueError(f"population initiale de {len(population)} individus, attendu {config.pop_size}")
    best = population[0]  # renvoyé si le budget ne permet même pas une génération
    generation = 0
    try:
        while max_generations is None or generation < max_generations:
            gen_seed = int(rng.integers(0, 2**31 - 1))
            scores = np.array([fitness(ind, gen_seed, config.n_episodes) for ind in population])
            order = _rank(scores, rng)

            # Les parents sont choisis sur le score de la génération...
            parents = [population[i] for i in order[: config.n_parents]]
            if config.reevaluates_elite:
                # ... mais l'élite est choisie sur plus d'épisodes, pour ne pas garder un
                # individu simplement chanceux sur ses n_episodes parties.
                candidates = order[: config.elite_candidates]
                reeval_seed = int(rng.integers(0, 2**31 - 1))  # épisodes jamais joués
                n, m = config.n_episodes, config.elite_reeval_episodes
                combined = np.array([
                    (scores[i] * n + fitness(population[i], reeval_seed, m) * m) / (n + m)
                    for i in candidates
                ])
                elite_rank = _rank(combined, rng)
                elite_idx = candidates[elite_rank[: config.n_elite]]
                elite_score = float(combined[elite_rank[0]])
            else:
                elite_idx = order[: config.n_elite]
                elite_score = float(scores[order[0]])

            best = population[elite_idx[0]]
            generation += 1
            if on_generation is not None:
                on_generation(generation, elite_score)

            children = [population[i].copy() for i in elite_idx]
            while len(children) < config.pop_size:
                child = parents[rng.integers(config.n_parents)].copy()
                if rng.random() < config.crossover_rate:
                    other = parents[rng.integers(config.n_parents)]
                    mask = rng.random(child.size) < 0.5   # croisement uniforme gène à gène
                    child[mask] = other[mask]
                child += config.sigma * rng.standard_normal(child.size)
                children.append(child)
            population = children
    except BudgetExhausted:
        pass
    return best.copy()


def train(
    env_id: str,
    budget_steps: int,
    seed: int,
    hidden_size: int,
    reward_mode: str = "dense",
    log_path: str | None = None,
    config: GAConfig | None = None,
) -> TrainResult:
    """Entraîne le réseau par algorithme génétique (signature commune, CONVENTIONS.md §4)."""
    config = config or GAConfig()
    rng = np.random.default_rng(seed)
    n_in, n_out = env_dims(env_id)
    budget = StepBudget(budget_steps)
    population = [init_params(n_in, hidden_size, n_out, rng) for _ in range(config.pop_size)]

    def fitness(params: np.ndarray, episode_seed: int, n_episodes: int) -> float:
        return evaluate(params, env_id, hidden_size, n_episodes, episode_seed,
                        reward_mode, budget).score

    with CurveLogger(log_path, "ga", env_id, reward_mode, hidden_size, seed) as logger:
        best = evolve(fitness, population, config, rng,
                      on_generation=lambda gen, score: logger.log(budget.used, score))
        return TrainResult(params=best, steps_used=budget.used, wall_time_s=logger.elapsed())
