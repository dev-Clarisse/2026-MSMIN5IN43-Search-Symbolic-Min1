"""Tests des environnements et des modes de récompense (src/nograd/envs.py)."""

import gymnasium as gym
import numpy as np
import pytest

from nograd.envs import RewardModeWrapper, env_dims, make_env
from nograd.policy import MLPPolicy, init_params


class FakeEnv(gym.Env):
    """Environnement jouet : donne les récompenses de `rewards`, puis s'arrête.

    Permet de vérifier les wrappers sur des valeurs connues à l'avance.
    `truncate=True` simule une fin par limite de temps plutôt que par échec.
    """

    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, rewards, truncate=False):
        self.rewards, self.truncate = list(rewards), truncate

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        reward = self.rewards[self.t]
        self.t += 1
        last = self.t == len(self.rewards)
        terminated, truncated = (False, last) if self.truncate else (last, False)
        return np.zeros(1, dtype=np.float32), reward, terminated, truncated, {}


def play(env, n_steps):
    """Joue n_steps pas (action 0) et renvoie les récompenses et le dernier info."""
    env.reset(seed=0)
    rewards, info = [], {}
    for _ in range(n_steps):
        _, r, _, _, info = env.step(0)
        rewards.append(r)
    return rewards, info


# --- Wrapper sur des récompenses connues -------------------------------------

def test_dense_ne_change_rien():
    assert play(RewardModeWrapper(FakeEnv([1, 2, 3]), "dense"), 3)[0] == [1, 2, 3]


def test_delayed_donne_tout_a_la_fin():
    assert play(RewardModeWrapper(FakeEnv([1, 2, 3]), "delayed"), 3)[0] == [0, 0, 6]


@pytest.mark.parametrize("seuil, attendu", [(5, 1.0), (6, 1.0), (10, 0.0)])
def test_binary_selon_le_seuil(seuil, attendu):
    rewards, _ = play(RewardModeWrapper(FakeEnv([1, 2, 3]), "binary", seuil), 3)
    assert rewards == [0, 0, attendu]   # score 6 : réussi si 6 >= seuil


def test_fin_par_limite_de_temps_aussi_recompensee():
    """CartPole s'arrête par troncature à 500 pas : la récompense doit tomber quand même."""
    assert play(RewardModeWrapper(FakeEnv([1, 2, 3], truncate=True), "delayed"), 3)[0] == [0, 0, 6]


def test_reset_remet_le_score_a_zero():
    env = RewardModeWrapper(FakeEnv([1, 2, 3]), "delayed")
    play(env, 3)
    assert play(env, 3)[0] == [0, 0, 6]   # pas 12 : le 1er épisode ne déborde pas


def test_info_contient_la_recompense_d_origine():
    env = RewardModeWrapper(FakeEnv([1, 2, 3]), "binary", 100)
    rewards, info = play(env, 3)
    assert rewards[-1] == 0.0
    assert info["original_reward"] == 3.0 and info["original_return"] == 6.0


def test_mode_inconnu_refuse():
    with pytest.raises(ValueError):
        RewardModeWrapper(FakeEnv([1]), "sparse")


def test_binary_sans_seuil_refuse():
    with pytest.raises(ValueError):
        RewardModeWrapper(FakeEnv([1]), "binary")


# --- make_env et env_dims sur les vrais environnements -----------------------

def test_make_env_refuse_mode_inconnu():
    with pytest.raises(ValueError):
        make_env("CartPole-v1", "sparse")


def test_make_env_binary_refuse_env_sans_seuil():
    with pytest.raises(ValueError):
        make_env("Acrobot-v1", "binary")


@pytest.mark.parametrize("env_id, dims", [("CartPole-v1", (4, 2)), ("LunarLander-v3", (8, 4))])
def test_env_dims(env_id, dims):
    assert env_dims(env_id) == dims


def test_env_dims_refuse_actions_continues():
    with pytest.raises(ValueError):
        env_dims("Pendulum-v1")


def score_episode(env_id, mode, policy, seed):
    """Joue un épisode complet ; renvoie (somme des récompenses reçues, info final)."""
    env = make_env(env_id, mode)
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy.act(obs))
        total += r
        done = term or trunc
    env.close()
    return total, info


@pytest.mark.parametrize("env_id", ["CartPole-v1", "LunarLander-v3"])
def test_delayed_conserve_le_score_total(env_id):
    """Même politique, même graine : le score total est identique en dense et delayed."""
    n_in, n_out = env_dims(env_id)
    policy = MLPPolicy(init_params(n_in, 16, n_out, np.random.default_rng(3)), n_in, 16, n_out)
    dense, info = score_episode(env_id, "dense", policy, seed=5)
    delayed, _ = score_episode(env_id, "delayed", policy, seed=5)
    assert np.isclose(dense, delayed)
    assert np.isclose(info["original_return"], dense)


def test_binary_cartpole_coherent_avec_le_score_d_origine():
    policy = MLPPolicy(init_params(4, 16, 2, np.random.default_rng(0)), 4, 16, 2)
    binary, info = score_episode("CartPole-v1", "binary", policy, seed=0)
    assert binary == (1.0 if info["original_return"] >= 500 else 0.0)
