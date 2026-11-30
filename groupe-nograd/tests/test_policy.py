"""Tests du réseau commun (src/nograd/policy.py)."""

import numpy as np
import pytest

from nograd.policy import MLPPolicy, flatten, init_params, n_params, unflatten


# --- Nombre de paramètres -------------------------------------------------

@pytest.mark.parametrize(
    "dims, expected",
    [
        ((4, 16, 2), 114),   # CartPole (valeur de CONVENTIONS.md)
        ((8, 32, 4), 420),   # LunarLander
        ((1, 1, 1), 4),      # cas minimal : w1, b1, w2, b2
    ],
)
def test_n_params(dims, expected):
    assert n_params(*dims) == expected


def test_n_params_refuse_dimension_nulle():
    with pytest.raises(ValueError):
        n_params(4, 0, 2)


# --- Format du vecteur plat ----------------------------------------------

def test_aller_retour_vecteur_reseau_vecteur():
    rng = np.random.default_rng(0)
    params = rng.normal(size=n_params(4, 16, 2))
    assert np.array_equal(flatten(*unflatten(params, 4, 16, 2)), params)


def test_ordre_des_poids_conforme_aux_conventions():
    """[W1 ligne par ligne, b1, W2 ligne par ligne, b2] : on vérifie avec 0, 1, 2, ..."""
    params = np.arange(n_params(2, 3, 2), dtype=float)  # 2*3 + 3 + 3*2 + 2 = 17
    W1, b1, W2, b2 = unflatten(params, 2, 3, 2)
    assert np.array_equal(W1, [[0, 1, 2], [3, 4, 5]])
    assert np.array_equal(b1, [6, 7, 8])
    assert np.array_equal(W2, [[9, 10], [11, 12], [13, 14]])
    assert np.array_equal(b2, [15, 16])


@pytest.mark.parametrize("taille", [113, 115, 0])
def test_vecteur_de_mauvaise_taille_refuse(taille):
    with pytest.raises(ValueError):
        unflatten(np.zeros(taille), 4, 16, 2)


def test_vecteur_2d_refuse():
    with pytest.raises(ValueError):
        unflatten(np.zeros((1, 114)), 4, 16, 2)


# --- Initialisation --------------------------------------------------------

def test_init_params_taille_et_reproductibilite():
    a = init_params(8, 32, 4, np.random.default_rng(42))
    b = init_params(8, 32, 4, np.random.default_rng(42))
    c = init_params(8, 32, 4, np.random.default_rng(43))
    assert a.shape == (420,) and a.dtype == np.float64
    assert np.array_equal(a, b)          # même graine -> mêmes poids
    assert not np.array_equal(a, c)      # autre graine -> autres poids


def test_init_params_biais_nuls():
    _, b1, _, b2 = unflatten(init_params(4, 16, 2, np.random.default_rng(0)), 4, 16, 2)
    assert not b1.any() and not b2.any()


# --- Politique ---------------------------------------------------------------

def test_forward_calcul_a_la_main():
    """Réseau 1-1-2 : on recalcule la sortie à la main."""
    # W1 = 2, b1 = 0.5, W2 = [1, -1], b2 = [0, 0.1]
    policy = MLPPolicy(np.array([2.0, 0.5, 1.0, -1.0, 0.0, 0.1]), 1, 1, 2)
    h = np.tanh(2.0 * 3.0 + 0.5)
    assert np.allclose(policy.forward(np.array([3.0])), [h, -h + 0.1])
    assert policy.act(np.array([3.0])) == 0   # h > -h + 0.1
    assert policy.act(np.array([-3.0])) == 1  # h < 0 donc -h + 0.1 > h


def test_act_renvoie_une_action_valide_et_deterministe():
    rng = np.random.default_rng(1)
    policy = MLPPolicy(init_params(8, 32, 4, rng), 8, 32, 4)
    for _ in range(50):
        obs = rng.normal(size=8)
        action = policy.act(obs)
        assert isinstance(action, int) and 0 <= action < 4
        assert policy.act(obs) == action


def test_forward_accepte_un_lot_d_observations():
    rng = np.random.default_rng(2)
    policy = MLPPolicy(init_params(4, 16, 2, rng), 4, 16, 2)
    batch = rng.normal(size=(10, 4))
    out = policy.forward(batch)
    assert out.shape == (10, 2)
    assert np.allclose(out[3], policy.forward(batch[3]))


def test_act_refuse_une_observation_de_mauvaise_taille():
    policy = MLPPolicy(np.zeros(114), 4, 16, 2)
    with pytest.raises(ValueError):
        policy.act(np.zeros(5))


def test_politique_independante_du_vecteur_d_origine():
    """Modifier le vecteur après coup (comme le fera le GA) ne change pas la politique."""
    params = np.zeros(114)
    policy = MLPPolicy(params, 4, 16, 2)
    params[:] = 99.0
    assert np.all(policy.W1 == 0.0)


def test_fonctionne_sur_une_vraie_observation_cartpole():
    gym = pytest.importorskip("gymnasium")
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=0)
    policy = MLPPolicy(init_params(4, 16, 2, np.random.default_rng(0)), 4, 16, 2)
    action = policy.act(obs)
    assert env.action_space.contains(action)
    env.close()
