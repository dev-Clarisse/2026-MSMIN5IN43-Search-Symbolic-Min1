"""CMA-ES sur les poids du réseau

Principe : on ne garde pas une population fixe comme le GA. On garde une
DISTRIBUTION gaussienne N(m, sigma² C) dans l'espace des poids :
  - m     : la moyenne = « le meilleur réseau actuel » ;
  - sigma : la taille du pas (à quel point on explore loin) ;
  - C     : la matrice de covariance (dans quelles DIRECTIONS on explore).
À chaque génération :
  1. ask()  : on tire lambda vecteurs de poids dans cette gaussienne ;
  2. on évalue chacun (fitness = récompense moyenne, mêmes épisodes pour tous) ;
  3. tell() : la bibliothèque déplace m vers les meilleurs et adapte sigma et C.

C a n x n cases (n = nombre de poids) : mémoire O(n²) et mise à jour au moins
O(n²) par génération. C'est ce qui fait décrocher CMA-ES quand le réseau grossit.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cma
import numpy as np

from nograd.envs import env_dims
from nograd.evaluate import BudgetExhausted, StepBudget, evaluate
from nograd.policy import init_params
from nograd.training import CurveLogger, TrainResult


@dataclass
class CMAESConfig:
    sigma0: float = 0.5          # taille de pas initiale
    popsize: int | None = None   # None = défaut de cma : 4 + 3 ln(n)
    n_episodes: int = 5          # épisodes par évaluation d'un individu
    diagonal: bool = False       # True = covariance diagonale (sep-CMA, O(n)) pour les gros réseaux


# fitness(params, graine, n_episodes) -> score moyen (à MAXIMISER) ; peut lever BudgetExhausted
FitnessFn = Callable[[np.ndarray, int, int], float]


def optimize(
    fitness: FitnessFn,
    x0: np.ndarray,
    config: CMAESConfig,
    seed: int,
    on_generation: Callable[[int, float], None] | None = None,
    max_generations: int | None = None,
) -> np.ndarray:
    """Boucle ask/tell. Ne connaît pas gymnasium : testable sur un problème jouet.

    Renvoie la moyenne m de la dernière génération complète (moins bruitée
    qu'un individu qui a juste eu de la chance sur ses épisodes).
    """
    rng = np.random.default_rng(seed)
    opts = {
        "seed": seed + 1,     # dans cma, seed = 0 veut dire « aléatoire » (CONVENTIONS §6)
        "verbose": -9,        # pas d'affichage : on écrit dans le CSV
        "CMA_diagonal": config.diagonal,
    }
    if config.popsize is not None:
        opts["popsize"] = config.popsize
    es = cma.CMAEvolutionStrategy(np.asarray(x0, dtype=np.float64), config.sigma0, opts)
    best = es.mean.copy()
    generation = 0
    try:
        while max_generations is None or generation < max_generations:
            solutions = es.ask()
            gen_seed = int(rng.integers(0, 2**31 - 1))   # mêmes épisodes pour tous
            scores = [fitness(x, gen_seed, config.n_episodes) for x in solutions]
            es.tell(solutions, [-s for s in scores])     # cma minimise
            best = es.mean.copy()
            generation += 1
            if on_generation is not None:
                on_generation(generation, max(scores))
    except BudgetExhausted:
        pass  # génération incomplète ignorée : on renvoie la dernière moyenne
    return best


def train(
    env_id: str,
    budget_steps: int,
    seed: int,
    hidden_size: int,
    reward_mode: str = "dense",
    log_path: str | None = None,
    config: CMAESConfig | None = None,
) -> TrainResult:
    """Entraîne le réseau par CMA-ES (signature commune, CONVENTIONS.md §4)."""
    config = config or CMAESConfig()
    rng = np.random.default_rng(seed)
    n_in, n_out = env_dims(env_id)
    budget = StepBudget(budget_steps)
    x0 = init_params(n_in, hidden_size, n_out, rng)

    def fitness(params: np.ndarray, episode_seed: int, n_episodes: int) -> float:
        return evaluate(params, env_id, hidden_size, n_episodes, episode_seed,
                        reward_mode, budget).score

    with CurveLogger(log_path, "cmaes", env_id, reward_mode, hidden_size, seed) as logger:
        best = optimize(fitness, x0, config, seed,
                        on_generation=lambda gen, score: logger.log(budget.used, score))
        return TrainResult(params=best, steps_used=budget.used, wall_time_s=logger.elapsed())