"""Tests des baselines : réseau aléatoire, actions au hasard, règle à la main CartPole."""

import numpy as np

from nograd.baselines import cartpole_rule_params, random_action_returns, train
from nograd.policy import init_params
from nograd.train import preview_score


def test_reseau_aleatoire_ne_consomme_aucun_pas():
    result = train("LunarLander-v3", 1_000_000, seed=0, hidden_size=32)
    assert result.steps_used == 0
    assert result.params.shape == (420,)


def test_reseau_aleatoire_part_du_meme_point_que_le_ga():
    """Même seed -> mêmes poids que le 1er individu initial du GA (et que x0 de CMA-ES)."""
    result = train("CartPole-v1", 0, seed=2, hidden_size=16)
    expected = init_params(4, 16, 2, np.random.default_rng(2))
    np.testing.assert_array_equal(result.params, expected)


def test_actions_au_hasard_sur_cartpole():
    scores = random_action_returns("CartPole-v1", n_episodes=20)
    assert len(scores) == 20
    assert 8 <= np.mean(scores) <= 60  # le hasard tient ~20 pas en moyenne
    assert scores == random_action_returns("CartPole-v1", n_episodes=20)  # reproductible


def test_regle_a_la_main_resout_cartpole():
    params = cartpole_rule_params(16)
    assert params.shape == (114,)
    assert preview_score(params, "CartPole-v1", 16, n_episodes=10) == 500.0
