"""Tests de CMA-ES """

import csv

import numpy as np

from nograd.cmaes import CMAESConfig, optimize, train
from nograd.evaluate import BudgetExhausted
from nograd.training import CURVE_COLUMNS

# Problème jouet : retrouver un vecteur cible 
CIBLE = np.array([1.0, -2.0, 0.5, 3.0, -1.0])


def sphere(params, seed=0, n_episodes=1):
    """Maximum 0, atteint exactement en CIBLE."""
    return -float(np.sum((params - CIBLE) ** 2))


def test_cmaes_resout_le_probleme_jouet():
    best = optimize(sphere, np.zeros(CIBLE.size), CMAESConfig(sigma0=1.0), seed=0,
                    max_generations=200)
    assert sphere(best) > -1e-6   # au départ, la distance^2 vaut 15.25


def test_cmaes_diagonal_resout_aussi_le_probleme_jouet():
    best = optimize(sphere, np.zeros(CIBLE.size), CMAESConfig(sigma0=1.0, diagonal=True),
                    seed=0, max_generations=200)
    assert sphere(best) > -1e-6


def test_meme_seed_meme_resultat():
    a = optimize(sphere, np.zeros(5), CMAESConfig(), seed=3, max_generations=20)
    b = optimize(sphere, np.zeros(5), CMAESConfig(), seed=3, max_generations=20)
    np.testing.assert_array_equal(a, b)


def test_seed_zero_n_est_pas_aleatoire():
    """Dans cma, seed=0 veut dire « aléatoire » : notre +1 doit l'éviter."""
    a = optimize(sphere, np.zeros(5), CMAESConfig(), seed=0, max_generations=10)
    b = optimize(sphere, np.zeros(5), CMAESConfig(), seed=0, max_generations=10)
    np.testing.assert_array_equal(a, b)


def test_budget_epuise_arrete_proprement():
    appels = {"n": 0}

    def fitness_limitee(params, seed, n_episodes):
        appels["n"] += 1
        if appels["n"] > 30:
            raise BudgetExhausted
        return sphere(params)

    best = optimize(fitness_limitee, np.zeros(5), CMAESConfig(), seed=0)
    assert best.shape == (5,)


def test_train_cartpole_respecte_le_budget_et_ecrit_la_courbe(tmp_path):
    log = tmp_path / "courbe.csv"
    result = train("CartPole-v1", budget_steps=5_000, seed=0, hidden_size=4, log_path=str(log))
    assert result.steps_used <= 5_000
    assert result.params.shape == ((4 + 1) * 4 + (4 + 1) * 2,)
    with open(log, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == CURVE_COLUMNS
    assert len(rows) > 1 and rows[1][0] == "cmaes"


def test_train_reproductible():
    a = train("CartPole-v1", budget_steps=3_000, seed=1, hidden_size=4)
    b = train("CartPole-v1", budget_steps=3_000, seed=1, hidden_size=4)
    np.testing.assert_array_equal(a.params, b.params)
    assert a.steps_used == b.steps_used