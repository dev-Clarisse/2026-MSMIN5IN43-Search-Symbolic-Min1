"""Tests du vérificateur indépendant """

import csv

import numpy as np
import pytest

from nograd.policy import init_params, n_params
from nograd.training import TrainResult
from nograd.verifier import (FINAL_COLUMNS, VerificationError, append_final_score,
                             verify)


def resultat(params, steps_used=100):
    return TrainResult(params=params, steps_used=steps_used, wall_time_s=0.0)


def params_cartpole(h=4, seed=0):
    return init_params(4, h, 2, np.random.default_rng(seed))


def test_rejette_un_budget_depasse():
    with pytest.raises(VerificationError, match="budget"):
        verify(resultat(params_cartpole(), steps_used=1_001), "CartPole-v1", 4,
               budget_steps=1_000, n_episodes=1)


def test_accepte_un_budget_tout_juste_respecte():
    v = verify(resultat(params_cartpole(), steps_used=1_000), "CartPole-v1", 4,
               budget_steps=1_000, n_episodes=2)
    assert v.n_test_episodes == 2


def test_rejette_un_vecteur_de_mauvaise_taille():
    mauvais = np.zeros(n_params(4, 4, 2) + 1)
    with pytest.raises(VerificationError, match="forme"):
        verify(resultat(mauvais), "CartPole-v1", 4, budget_steps=1_000, n_episodes=1)


def test_rejette_un_vecteur_d_un_autre_environnement():
    lunar = init_params(8, 4, 4, np.random.default_rng(0))
    with pytest.raises(VerificationError):
        verify(resultat(lunar), "CartPole-v1", 4, budget_steps=1_000, n_episodes=1)


def test_deterministe_memes_episodes_de_test():
    p = params_cartpole()
    a = verify(resultat(p), "CartPole-v1", 4, budget_steps=1_000, n_episodes=5)
    b = verify(resultat(p), "CartPole-v1", 4, budget_steps=1_000, n_episodes=5)
    assert a.scores == b.scores


def test_score_dense_meme_si_entraine_en_binary():
    """Le vérificateur ignore le mode d'entraînement : CartPole dense donne >= 1 par épisode."""
    v = verify(resultat(params_cartpole()), "CartPole-v1", 4, budget_steps=1_000, n_episodes=3)
    assert all(s >= 1 for s in v.scores)


def test_ecrit_le_csv_final(tmp_path):
    path = tmp_path / "final_scores.csv"
    v = verify(resultat(params_cartpole()), "CartPole-v1", 4, budget_steps=1_000, n_episodes=2)
    append_final_score(path, "cmaes", "CartPole-v1", "dense", 4, 0, 100, v)
    append_final_score(path, "cmaes", "CartPole-v1", "dense", 4, 1, 100, v)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == FINAL_COLUMNS
    assert len(rows) == 3