"""Tests de l'algorithme génétique (src/nograd/ga.py) et de training.py."""

import csv

import numpy as np
import pytest

from nograd.envs import make_env
from nograd.evaluate import BudgetExhausted, run_episode
from nograd.ga import GAConfig, evolve, train
from nograd.policy import MLPPolicy
from nograd.training import CURVE_COLUMNS

# --- Problème jouet : retrouver un vecteur cible -----------------------------
# fitness = -distance² à la cible : maximum 0, atteint exactement en CIBLE.
CIBLE = np.array([1.0, -2.0, 0.5, 3.0, -1.0])


def sphere(params, seed=0, n_episodes=1):
    return -float(np.sum((params - CIBLE) ** 2))


def population_initiale(rng, taille=30):
    return [rng.normal(size=CIBLE.size) for _ in range(taille)]


def test_ga_trouve_la_cible_du_probleme_jouet():
    rng = np.random.default_rng(0)
    config = GAConfig(pop_size=30, n_parents=6, sigma=0.05)
    best = evolve(sphere, population_initiale(rng), config, rng, max_generations=200)
    assert sphere(best) > -0.01   # au départ, la distance² vaut ~20


@pytest.mark.parametrize("crossover_rate", [0.0, 0.5, 1.0])
def test_ga_ameliore_avec_et_sans_croisement(crossover_rate):
    rng = np.random.default_rng(1)
    pop = population_initiale(rng)
    depart = max(sphere(p) for p in pop)
    config = GAConfig(pop_size=30, n_parents=6, sigma=0.05, crossover_rate=crossover_rate)
    best = evolve(sphere, pop, config, rng, max_generations=50)
    assert sphere(best) > depart


def test_meilleur_score_ne_baisse_jamais_grace_a_l_elitisme():
    """Fitness déterministe + élitisme : le meilleur score par génération est croissant."""
    rng = np.random.default_rng(2)
    historique = []
    evolve(sphere, population_initiale(rng), GAConfig(pop_size=30, n_parents=6), rng,
           on_generation=lambda gen, score: historique.append(score), max_generations=40)
    assert len(historique) == 40
    assert all(b >= a for a, b in zip(historique, historique[1:]))


def test_budget_epuise_renvoie_l_elite_de_la_derniere_generation_complete():
    appels = {"n": 0}

    def fitness_limitee(params, seed, n_episodes):
        appels["n"] += 1
        if appels["n"] > 75:            # 2 générations complètes de 30, puis la 3e s'interrompt
            raise BudgetExhausted
        return sphere(params)

    rng = np.random.default_rng(3)
    historique = []
    best = evolve(fitness_limitee, population_initiale(rng), GAConfig(pop_size=30, n_parents=6),
                  rng, on_generation=lambda gen, score: historique.append(score))
    assert len(historique) == 2
    assert np.isclose(sphere(best), historique[-1])


@pytest.mark.parametrize("kwargs", [
    dict(pop_size=10, n_parents=20),     # plus de parents que d'individus
    dict(n_elite=0),
    dict(sigma=0.0),
    dict(crossover_rate=1.5),
])
def test_configuration_invalide_refusee(kwargs):
    with pytest.raises(ValueError):
        GAConfig(**kwargs)


def test_population_de_mauvaise_taille_refusee():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        evolve(sphere, population_initiale(rng, taille=5), GAConfig(pop_size=30, n_parents=6), rng)


# --- Sur CartPole ------------------------------------------------------------

def test_train_respecte_le_budget_et_le_format(tmp_path):
    log = tmp_path / "curves" / "ga.csv"
    result = train("CartPole-v1", budget_steps=20_000, seed=0, hidden_size=16, log_path=str(log))
    assert result.params.shape == (114,)
    assert result.steps_used <= 20_000
    assert result.wall_time_s > 0
    with open(log, encoding="utf-8") as f:
        lignes = list(csv.reader(f))
    assert lignes[0] == CURVE_COLUMNS
    assert len(lignes) >= 2                    # au moins une génération complète
    assert lignes[1][:5] == ["ga", "CartPole-v1", "dense", "16", "0"]
    pas = [int(l[5]) for l in lignes[1:]]
    assert pas == sorted(pas)
    assert pas[-1] <= 20_000


def test_budget_trop_petit_pour_une_generation(tmp_path):
    """Budget < une génération : aucun point de courbe, mais un résultat valide quand même."""
    log = tmp_path / "ga.csv"
    result = train("CartPole-v1", budget_steps=500, seed=0, hidden_size=16, log_path=str(log))
    assert result.params.shape == (114,)
    assert result.steps_used == 500
    with open(log, encoding="utf-8") as f:
        assert len(list(csv.reader(f))) == 1   # en-tête seul


def test_train_reproductible():
    a = train("CartPole-v1", budget_steps=3_000, seed=4, hidden_size=8)
    b = train("CartPole-v1", budget_steps=3_000, seed=4, hidden_size=8)
    assert np.array_equal(a.params, b.params)
    assert a.steps_used == b.steps_used


def test_train_apprend_cartpole():
    """Avec 100 000 pas (~3 s), le GA dépasse largement un réseau aléatoire (~20-50)
    sur des épisodes de test jamais vus pendant l'entraînement (graines >= 10 000)."""
    result = train("CartPole-v1", budget_steps=100_000, seed=0, hidden_size=16)
    env = make_env("CartPole-v1")
    policy = MLPPolicy(result.params, 4, 16, 2)
    scores = [run_episode(policy, env, 10_000 + i)[0] for i in range(10)]
    env.close()
    assert np.mean(scores) >= 300


# --- Réévaluation de l'élite ----------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(elite_candidates=10),                           # sans elite_reeval_episodes
    dict(elite_reeval_episodes=20),                      # sans elite_candidates
    dict(n_elite=3, elite_candidates=2, elite_reeval_episodes=20),  # moins de candidats que d'élites
    dict(n_episodes=0),
])
def test_configuration_de_reevaluation_invalide(kwargs):
    with pytest.raises(ValueError):
        GAConfig(**kwargs)


def test_reevaluation_demasque_l_individu_chanceux():
    """X paraît le meilleur sur ses 5 épisodes (10 contre 9) mais vaut 0 en réalité ;
    Y vaut vraiment 9. Sans réévaluation, l'élite est X ; avec, c'est Y."""
    x = np.array([10.0, 0.0])   # [score apparent (n_episodes), vrai score (réévaluation)]
    y = np.array([9.0, 9.0])
    z = np.array([-5.0, -5.0])

    def fitness(params, seed, n_episodes):
        return params[0] if n_episodes == 5 else params[1]

    def elite(config):
        rng = np.random.default_rng(0)
        return evolve(fitness, [x, y, z], config, rng, max_generations=1)

    sans = GAConfig(pop_size=3, n_parents=2, n_episodes=5)
    avec = GAConfig(pop_size=3, n_parents=2, n_episodes=5,
                    elite_candidates=2, elite_reeval_episodes=20)
    assert np.array_equal(elite(sans), x)
    assert np.array_equal(elite(avec), y)   # (9*5 + 9*20)/25 = 9  >  (10*5 + 0*20)/25 = 2


def test_reevaluation_sur_des_episodes_nouveaux():
    appels = []

    def fitness(params, seed, n_episodes):
        appels.append((seed, n_episodes))
        return sphere(params)

    rng = np.random.default_rng(0)
    config = GAConfig(pop_size=30, n_parents=6, n_episodes=5,
                      elite_candidates=4, elite_reeval_episodes=20)
    evolve(fitness, population_initiale(rng), config, rng, max_generations=1)
    generation, reeval = appels[:30], appels[30:]
    assert len(reeval) == 4 and all(n == 20 for _, n in reeval)
    assert all(n == 5 for _, n in generation)
    assert reeval[0][0] != generation[0][0]   # autre graine : d'autres parties


def test_train_avec_reevaluation_respecte_le_budget():
    config = GAConfig(elite_candidates=10, elite_reeval_episodes=20)
    result = train("CartPole-v1", budget_steps=30_000, seed=0, hidden_size=16, config=config)
    assert result.steps_used <= 30_000
    assert result.params.shape == (114,)
