"""Tests de la démo (src/nograd/demo.py), sans ouvrir de fenêtre."""

import numpy as np
import pytest

from nograd.demo import main
from nograd.policy import n_params


def test_demo_reseau_aleatoire_cartpole():
    scores = main(["--episodes", "3", "--no-render"])
    assert len(scores) == 3
    assert all(1 <= s <= 500 for s in scores)   # CartPole : 1 point par pas, 500 max


def test_demo_reproductible():
    assert main(["--episodes", "2", "--no-render", "--seed", "7"]) == \
           main(["--episodes", "2", "--no-render", "--seed", "7"])


def test_demo_charge_des_poids_sauvegardes(tmp_path):
    fichier = tmp_path / "poids.npy"
    np.save(fichier, np.zeros(n_params(4, 16, 2)))
    scores = main(["--params", str(fichier), "--episodes", "2", "--no-render"])
    assert len(scores) == 2


def test_demo_refuse_des_poids_de_mauvaise_taille(tmp_path):
    fichier = tmp_path / "poids.npy"
    np.save(fichier, np.zeros(10))
    with pytest.raises(ValueError):
        main(["--params", str(fichier), "--episodes", "1", "--no-render"])
