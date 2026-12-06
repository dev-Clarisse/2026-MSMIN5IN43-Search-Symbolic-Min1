"""Baseline par rétropropagation : PPO de Stable-Baselines3 (méthode (c) du sujet C3).

Même réseau que le GA et CMA-ES (CONVENTIONS.md, section 3) :
    policy_kwargs = dict(net_arch=dict(pi=[h], vf=[h]), activation_fn=torch.nn.Tanh)
L'« acteur » de PPO est alors exactement notre MLP n_in-h-n_out. PPO entraîne
EN PLUS un « critique » (vf) de même taille, que l'évolution n'a pas : à dire
honnêtement en soutenance.

Trois points pour une comparaison équitable :

1. Budget en pas d'environnement. SB3 collecte les pas par paquets de
   `n_steps x n_envs` (un « rollout ») et termine toujours le paquet commencé.
   On demande donc à SB3 un nombre de pas multiple de la taille du rollout,
   arrondi vers le bas : le budget n'est jamais dépassé. Un wrapper
   (`StepCounter`) recompte de son côté chaque appel à `env.step()`, et c'est
   lui qui fournit `steps_used`.
2. Mêmes environnements : on passe par `make_env` (mêmes modes de récompense).
3. Même évaluation : à la fin, les poids de l'acteur sont convertis dans notre
   vecteur plat (`actor_to_params`). Le vérificateur les évalue donc avec le
   même code que ceux du GA et de CMA-ES : MLPPolicy, action = argmax.
   Pendant l'entraînement, PPO joue une politique STOCHASTIQUE (il tire
   l'action selon les probabilités) ; on évalue sa version déterministe.

Hyperparamètres : ceux réglés par RL Baselines3 Zoo (fichier ppo.yml) pour
CartPole-v1 et LunarLander-v3, seule l'architecture est imposée par le projet.
On ne les a pas re-réglés nous-mêmes : à mentionner dans les limites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from nograd.envs import env_dims, make_env
from nograd.policy import flatten, n_params
from nograd.training import CurveLogger, TrainResult


def _linear(start: float):
    """Valeur qui décroît linéairement de `start` à 0 au cours de l'entraînement."""
    return lambda progress_remaining: progress_remaining * start


# Hyperparamètres de RL Baselines3 Zoo (hors architecture du réseau).
# Les clés autres que n_envs sont passées telles quelles à PPO(...).
ZOO_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "CartPole-v1": dict(n_envs=8, n_steps=32, batch_size=256, gae_lambda=0.8, gamma=0.98,
                        n_epochs=20, ent_coef=0.0, learning_rate=_linear(1e-3),
                        clip_range=_linear(0.2)),
    "LunarLander-v3": dict(n_envs=16, n_steps=1024, batch_size=64, gae_lambda=0.98,
                           gamma=0.999, n_epochs=4, ent_coef=0.01),
}


@dataclass
class PPOConfig:
    # Remplace certains hyperparamètres du zoo, ex. {"n_epochs": 10}.
    overrides: dict[str, Any] = field(default_factory=dict)
    # 1 thread PyTorch : plus rapide pour un si petit réseau, et permet de lancer
    # plusieurs runs en parallèle sans qu'ils se gênent.
    torch_threads: int = 1


class StepCounter(gym.Wrapper):
    """Compte les appels à `env.step()` dans un compteur partagé entre les copies de l'env."""

    def __init__(self, env: gym.Env, counter: list[int]) -> None:
        super().__init__(env)
        self.counter = counter

    def step(self, action):
        self.counter[0] += 1
        return self.env.step(action)


class _CurveCallback(BaseCallback):
    """Écrit une ligne de courbe à la fin de chaque rollout (format commun, CONVENTIONS §8).

    train_reward = `ep_rew_mean` de SB3 : récompense moyenne (selon le reward_mode)
    des 100 derniers épisodes joués par la politique stochastique.
    """

    def __init__(self, logger: CurveLogger, counter: list[int]) -> None:
        super().__init__()
        self.curve = logger
        self.counter = counter

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        episodes = self.model.ep_info_buffer
        if episodes:  # pas encore d'épisode terminé au tout début
            self.curve.log(self.counter[0], float(np.mean([ep["r"] for ep in episodes])))


def make_model(env_id: str, hidden_size: int, seed: int, reward_mode: str = "dense",
               budget_steps: int | None = None, config: PPOConfig | None = None,
               counter: list[int] | None = None) -> tuple[PPO, int]:
    """Construit le modèle PPO ; renvoie (modèle, nombre de pas à demander à SB3).

    Si le budget est plus petit qu'un rollout (tests à budget minuscule), on
    réduit n_steps (et au besoin n_envs) pour qu'au moins un rollout tienne.
    """
    config = config or PPOConfig()
    hp = {**ZOO_HYPERPARAMS.get(env_id, {}), **config.overrides}
    n_envs = int(hp.pop("n_envs", 1))
    n_steps = int(hp.pop("n_steps", 2048))
    batch_size = int(hp.pop("batch_size", 64))

    total = budget_steps
    if budget_steps is not None:
        if budget_steps < n_envs * n_steps:
            n_envs = min(n_envs, budget_steps)
            n_steps = budget_steps // n_envs
            batch_size = n_envs * n_steps  # un seul mini-lot par époque
        rollout = n_envs * n_steps
        total = (budget_steps // rollout) * rollout  # arrondi vers le bas : budget respecté
    batch_size = min(batch_size, n_envs * n_steps)

    counter = counter if counter is not None else [0]
    vec_env = DummyVecEnv([
        lambda: Monitor(StepCounter(make_env(env_id, reward_mode), counter))
        for _ in range(n_envs)
    ])
    model = PPO(
        "MlpPolicy", vec_env, n_steps=n_steps, batch_size=batch_size, seed=seed,
        device="cpu", verbose=0,
        policy_kwargs=dict(net_arch=dict(pi=[hidden_size], vf=[hidden_size]),
                           activation_fn=torch.nn.Tanh),
        **hp,
    )
    return model, total


def actor_to_params(model: PPO) -> np.ndarray:
    """Convertit l'acteur PPO dans notre vecteur plat [W1, b1, W2, b2].

    PyTorch stocke une couche Linear en (sorties, entrées) et calcule x @ W.T :
    on TRANSPOSE pour retrouver notre convention (entrées, sorties), x @ W.
    """
    policy_net = model.policy.mlp_extractor.policy_net
    hidden_layers = [m for m in policy_net if isinstance(m, torch.nn.Linear)]
    if len(hidden_layers) != 1:
        raise ValueError(f"acteur à {len(hidden_layers)} couches cachées, notre MLP n'en a qu'une")
    first, last = hidden_layers[0], model.policy.action_net

    def arr(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float64)

    params = flatten(arr(first.weight).T, arr(first.bias), arr(last.weight).T, arr(last.bias))
    expected = n_params(first.in_features, first.out_features, last.out_features)
    assert params.size == expected  # garde-fou : même forme que notre MLP
    return params


def train(
    env_id: str,
    budget_steps: int,
    seed: int,
    hidden_size: int,
    reward_mode: str = "dense",
    log_path: str | None = None,
    config: PPOConfig | None = None,
) -> TrainResult:
    """Entraîne le réseau par PPO (signature commune, CONVENTIONS.md §4)."""
    config = config or PPOConfig()
    torch.set_num_threads(config.torch_threads)
    env_dims(env_id)  # vérifie que l'environnement convient à notre MLP
    counter = [0]
    model, total = make_model(env_id, hidden_size, seed, reward_mode, budget_steps,
                              config, counter)
    with CurveLogger(log_path, "ppo", env_id, reward_mode, hidden_size, seed) as logger:
        model.learn(total_timesteps=total, callback=_CurveCallback(logger, counter))
        steps_used = counter[0]
        if steps_used > budget_steps:  # ne doit jamais arriver, voir make_model
            raise RuntimeError(f"PPO a consommé {steps_used} pas pour un budget de {budget_steps}")
        params = actor_to_params(model)
        model.get_env().close()
        return TrainResult(params=params, steps_used=steps_used, wall_time_s=logger.elapsed())
