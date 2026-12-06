"""Éléments communs à toutes les méthodes d'entraînement (GA, CMA-ES, PPO).

- `TrainResult` : ce que renvoie la fonction `train(...)` de chaque méthode
  (CONVENTIONS.md, section 4).
- `CurveLogger` : écrit la courbe d'apprentissage au format CSV commun
  (CONVENTIONS.md, section 8), une ligne par génération / mise à jour.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CURVE_COLUMNS = ["method", "env", "reward_mode", "hidden_size", "seed",
                 "env_steps", "wall_time_s", "train_reward"]


@dataclass
class TrainResult:
    params: np.ndarray   # meilleur vecteur de poids trouvé (format de policy.py)
    steps_used: int      # pas d'environnement réellement consommés (<= budget)
    wall_time_s: float   # durée de l'entraînement, en secondes


class CurveLogger:
    """Écrit la courbe d'apprentissage d'un run dans un CSV.

    Avec `path=None`, il ne fait rien d'autre que mesurer le temps : pratique
    dans les tests. Le chronomètre démarre à la création du logger.

        with CurveLogger(path, "ga", env_id, reward_mode, hidden, seed) as logger:
            ...
            logger.log(env_steps=budget.used, train_reward=meilleur_score)
        logger.elapsed()  # durée en secondes
    """

    def __init__(self, path: str | Path | None, method: str, env_id: str,
                 reward_mode: str, hidden_size: int, seed: int) -> None:
        self._start = time.perf_counter()
        self._fixed = [method, env_id, reward_mode, hidden_size, seed]
        self._file = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(CURVE_COLUMNS)

    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def log(self, env_steps: int, train_reward: float) -> None:
        if self._file is not None:
            self._writer.writerow(self._fixed + [env_steps, round(self.elapsed(), 3),
                                                 float(train_reward)])
            self._file.flush()  # le CSV reste lisible même si le run est interrompu

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "CurveLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
