"""Tests de la baseline PPO : même réseau, conversion des poids, budget, reproductibilité."""

import csv

import numpy as np
import pytest

from nograd.envs import env_dims
from nograd.policy import MLPPolicy, n_params
from nograd.ppo_baseline import actor_to_params, make_model, train
from nograd.training import CURVE_COLUMNS


@pytest.mark.parametrize("env_id, hidden, expected", [
    ("CartPole-v1", 16, 114),
    ("LunarLander-v3", 32, 420),
])
def test_acteur_ppo_a_le_meme_nombre_de_poids_que_notre_mlp(env_id, hidden, expected):
    model, _ = make_model(env_id, hidden, seed=0)
    params = actor_to_params(model)
    assert params.shape == (expected,)
    assert params.size == n_params(*env_dims(env_id)[:1], hidden, env_dims(env_id)[1])


@pytest.mark.parametrize("env_id, hidden", [("CartPole-v1", 16), ("LunarLander-v3", 32)])
def test_conversion_donne_les_memes_actions_que_ppo(env_id, hidden):
    """Après conversion (avec transposition), notre MLP choisit la même action
    que l'acteur PPO en mode déterministe, sur des observations au hasard."""
    model, _ = make_model(env_id, hidden, seed=3)
    n_in, n_out = env_dims(env_id)
    policy = MLPPolicy(actor_to_params(model), n_in, hidden, n_out)
    obs = np.random.default_rng(0).normal(0, 1, size=(300, n_in)).astype(np.float32)
    ppo_actions, _ = model.predict(obs, deterministic=True)
    ours = [policy.act(o) for o in obs]
    assert list(ppo_actions) == ours


def test_conversion_reproduit_les_sorties_exactes():
    """Plus fort que l'argmax : les logits de PPO et nos sorties coïncident."""
    import torch
    model, _ = make_model("CartPole-v1", 16, seed=1)
    policy = MLPPolicy(actor_to_params(model), 4, 16, 2)
    obs = np.random.default_rng(1).normal(0, 1, size=(50, 4))
    with torch.no_grad():
        t = torch.as_tensor(obs, dtype=torch.float32)
        logits = model.policy.action_net(model.policy.mlp_extractor.forward_actor(t)).numpy()
    np.testing.assert_allclose(policy.forward(obs), logits, atol=1e-5)


@pytest.mark.parametrize("budget", [1000, 3000, 777])
def test_budget_jamais_depasse(budget):
    result = train("CartPole-v1", budget, seed=0, hidden_size=16)
    assert 0 < result.steps_used <= budget
    assert result.params.shape == (114,)


def test_budget_plus_petit_qu_un_rollout_lunarlander():
    # Un rollout LunarLander fait 16 x 1024 pas : on doit quand même tenir dans 500 pas.
    result = train("LunarLander-v3", 500, seed=0, hidden_size=32)
    assert 0 < result.steps_used <= 500


def test_meme_seed_memes_poids():
    a = train("CartPole-v1", 2048, seed=4, hidden_size=16)
    b = train("CartPole-v1", 2048, seed=4, hidden_size=16)
    c = train("CartPole-v1", 2048, seed=5, hidden_size=16)
    np.testing.assert_array_equal(a.params, b.params)
    assert not np.array_equal(a.params, c.params)


def test_courbe_au_format_commun(tmp_path):
    path = tmp_path / "curves" / "ppo.csv"
    result = train("CartPole-v1", 3000, seed=0, hidden_size=16, reward_mode="delayed",
                   log_path=str(path))
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == CURVE_COLUMNS
    assert {r["method"] for r in rows} == {"ppo"}
    assert {r["reward_mode"] for r in rows} == {"delayed"}
    steps = [int(r["env_steps"]) for r in rows]
    assert steps == sorted(steps) and steps[-1] <= result.steps_used


def test_ppo_apprend_sur_cartpole():
    """Après 50 000 pas, PPO tient bien plus longtemps que le hasard (~20 pas).

    Il n'est pas encore à 500 : avec ce petit réseau, il lui faut quelques
    centaines de milliers de pas (500/500 avec le budget de 500 000 pas).
    """
    from nograd.train import preview_score
    result = train("CartPole-v1", 50_000, seed=0, hidden_size=16)
    assert preview_score(result.params, "CartPole-v1", 16) > 80
