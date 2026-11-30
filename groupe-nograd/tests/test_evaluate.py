"""Tests de la fitness et du budget (src/nograd/evaluate.py)."""

import numpy as np
import pytest

from nograd.evaluate import (VERIFIER_SEED_START, BudgetExhausted, StepBudget,
                             episode_seeds, evaluate)
from nograd.policy import init_params

# Réseau 4-1-2 construit à la main : le neurone caché calcule
# tanh(angle + vitesse angulaire) et l'action 1 (pousser à droite) gagne
# quand il est positif. Règle « pousser du côté où le bâton tombe » :
# elle tient presque toujours les 500 pas de CartPole.
BONNE_POLITIQUE = np.array([0, 0, 1, 1,   0,   -1, 1,   0, 0], dtype=float)


def aleatoire(seed=0):
    return init_params(4, 16, 2, np.random.default_rng(seed))


# --- StepBudget --------------------------------------------------------------

def test_budget_compte_les_pas():
    b = StepBudget(10)
    b.consume(3)
    b.consume()
    assert (b.used, b.remaining, b.exhausted) == (4, 6, False)


def test_budget_ne_depasse_jamais_le_total():
    b = StepBudget(5)
    b.consume(5)
    assert b.exhausted
    with pytest.raises(BudgetExhausted):
        b.consume()
    assert b.used == 5          # le pas refusé n'a pas été compté


def test_budget_nul_refuse():
    with pytest.raises(ValueError):
        StepBudget(0)


# --- Graines d'épisode --------------------------------------------------------

def test_graines_reproductibles_et_sous_la_limite_du_verificateur():
    premier_appel, second_appel = episode_seeds(3, 50), episode_seeds(3, 50)
    assert premier_appel == second_appel
    assert premier_appel != episode_seeds(4, 50)
    assert all(0 <= s < VERIFIER_SEED_START for s in episode_seeds(3, 1000))


# --- evaluate -------------------------------------------------------------------

def test_bonne_politique_tient_cartpole():
    score, steps = evaluate(BONNE_POLITIQUE, "CartPole-v1", hidden_size=1, n_episodes=5)
    assert score >= 300
    assert score > evaluate(aleatoire(), "CartPole-v1", 16).score


def test_cartpole_dense_score_egal_aux_pas():
    """CartPole donne +1 par pas : score moyen = pas consommés / nb d'épisodes."""
    score, steps = evaluate(aleatoire(), "CartPole-v1", 16, n_episodes=4)
    assert score == steps / 4


def test_evaluation_reproductible():
    a = evaluate(aleatoire(1), "CartPole-v1", 16, seed=7)
    b = evaluate(aleatoire(1), "CartPole-v1", 16, seed=7)
    assert a == b


def test_delayed_meme_score_que_dense():
    params = init_params(8, 16, 4, np.random.default_rng(2))  # réseau LunarLander 8-16-4
    dense = evaluate(params, "LunarLander-v3", 16, n_episodes=2, seed=1)
    delayed = evaluate(params, "LunarLander-v3", 16, n_episodes=2, seed=1,
                       reward_mode="delayed")
    assert np.isclose(dense.score, delayed.score)
    assert dense.steps == delayed.steps


def test_binary_bonne_politique_vs_aleatoire():
    """En binary, le score est la proportion d'épisodes réussis (entre 0 et 1)."""
    bonne = evaluate(BONNE_POLITIQUE, "CartPole-v1", 1, n_episodes=5, reward_mode="binary")
    nulle = evaluate(np.zeros(114), "CartPole-v1", 16, n_episodes=5, reward_mode="binary")
    assert 0.0 < bonne.score <= 1.0
    assert nulle.score == 0.0   # poids nuls : toujours la même action, échec rapide


def test_budget_partage_entre_plusieurs_evaluations():
    budget = StepBudget(100_000)
    s1 = evaluate(aleatoire(), "CartPole-v1", 16, budget=budget).steps
    s2 = evaluate(aleatoire(5), "CartPole-v1", 16, budget=budget).steps
    assert budget.used == s1 + s2


def test_budget_epuise_pendant_l_evaluation():
    """La bonne politique joue ~2500 pas : avec 100 pas de budget, on s'arrête pile à 100."""
    budget = StepBudget(100)
    with pytest.raises(BudgetExhausted):
        evaluate(BONNE_POLITIQUE, "CartPole-v1", 1, budget=budget)
    assert budget.used == 100


def test_vecteur_de_mauvaise_taille_refuse():
    with pytest.raises(ValueError):
        evaluate(np.zeros(10), "CartPole-v1", 16)


def test_zero_episode_refuse():
    params = aleatoire()
    with pytest.raises(ValueError):
        evaluate(params, "CartPole-v1", 16, n_episodes=0)
