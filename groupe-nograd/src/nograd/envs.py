"""Création des environnements et modes de récompense (voir CONVENTIONS.md, section 2).

Règle du projet : on crée TOUJOURS un environnement avec `make_env`, jamais
avec `gym.make` directement. Cela garantit que les trois méthodes (GA, CMA-ES,
PPO) voient exactement la même tâche, avec le même mode de récompense.

Modes de récompense :
    "dense"   : récompense d'origine de gymnasium, à chaque pas ;
    "delayed" : 0 à chaque pas, puis la SOMME des récompenses d'origine au
                dernier pas de l'épisode (le score total est inchangé) ;
    "binary"  : 0 à chaque pas, puis 1 au dernier pas si l'épisode est réussi
                (score d'origine >= seuil de réussite), sinon 0.

Dans tous les modes, `info["original_reward"]` contient la récompense
d'origine du pas, et au dernier pas `info["original_return"]` contient le
score d'origine de l'épisode : utile pour les courbes et le vérificateur.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import gymnasium as gym
import numpy as np

REWARD_MODES = ("dense", "delayed", "binary")

# Score d'origine à atteindre pour qu'un épisode soit « réussi » (mode binary).
# CartPole : +1 par pas, plafonné à 500 pas -> réussi = tenir les 500 pas.
# LunarLander : 200 est le seuil « résolu » de la documentation gymnasium.
SUCCESS_THRESHOLD = {"CartPole-v1": 500.0, "LunarLander-v3": 200.0}

# Taille de couche cachée par défaut (CONVENTIONS.md, section 3).
DEFAULT_HIDDEN = {"CartPole-v1": 16, "LunarLander-v3": 32}


class RewardModeWrapper(gym.Wrapper):
    """Transforme la récompense d'un environnement selon le mode choisi."""

    def __init__(self, env: gym.Env, mode: str = "dense",
                 success_threshold: float | None = None) -> None:
        super().__init__(env)
        if mode not in REWARD_MODES:
            raise ValueError(f"mode de récompense inconnu : {mode!r}, attendu un de {REWARD_MODES}")
        if mode == "binary" and success_threshold is None:
            raise ValueError("le mode 'binary' a besoin d'un seuil de réussite")
        self.mode = mode
        self.success_threshold = success_threshold
        self._episode_return = 0.0

    def reset(self, **kwargs: Any):
        # Nouvel épisode : on repart de zéro (sinon le score déborderait
        # d'un épisode sur l'autre).
        self._episode_return = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        self._episode_return += reward
        info = dict(info)
        info["original_reward"] = reward
        done = terminated or truncated  # fin normale OU limite de temps atteinte

        if done:
            info["original_return"] = self._episode_return
        if self.mode == "dense":
            new_reward = reward
        elif not done:
            new_reward = 0.0
        elif self.mode == "delayed":
            new_reward = self._episode_return
        else:  # binary
            new_reward = 1.0 if self._episode_return >= self.success_threshold else 0.0
        return obs, new_reward, terminated, truncated, info


def make_env(env_id: str, reward_mode: str = "dense",
             render_mode: str | None = None) -> gym.Env:
    """Crée l'environnement `env_id` avec le mode de récompense demandé.

    `render_mode="human"` ouvre une fenêtre (démo) ; None pour les calculs.
    """
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"mode de récompense inconnu : {reward_mode!r}, attendu un de {REWARD_MODES}")
    threshold = SUCCESS_THRESHOLD.get(env_id)
    if reward_mode == "binary" and threshold is None:
        raise ValueError(f"pas de seuil de réussite défini pour {env_id} (voir SUCCESS_THRESHOLD)")
    env = gym.make(env_id, render_mode=render_mode)
    return RewardModeWrapper(env, reward_mode, threshold)


@lru_cache(maxsize=None)
def env_dims(env_id: str) -> tuple[int, int]:
    """(nombre d'entrées, nombre d'actions) de l'environnement.

    Vérifie au passage que l'environnement convient à notre MLP : observation
    = vecteur 1D, actions discrètes. Le résultat est mis en cache : on ne crée
    l'environnement qu'une fois par identifiant.
    """
    env = gym.make(env_id)
    try:
        obs_space, act_space = env.observation_space, env.action_space
        if not (isinstance(obs_space, gym.spaces.Box) and len(obs_space.shape) == 1):
            raise ValueError(f"{env_id} : observation non vectorielle ({obs_space}), non gérée par le MLP")
        if not isinstance(act_space, gym.spaces.Discrete):
            raise ValueError(f"{env_id} : actions non discrètes ({act_space}), non gérées par le MLP")
        return int(obs_space.shape[0]), int(act_space.n)
    finally:
        env.close()
