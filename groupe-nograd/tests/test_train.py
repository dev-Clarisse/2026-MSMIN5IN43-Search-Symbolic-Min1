"""Tests de la commande d'entraînement (src/nograd/train.py) et du lien avec la démo."""

import numpy as np
import pytest

from nograd import demo, train
from nograd.policy import hidden_from_n_params, n_params


@pytest.mark.parametrize("dims", [(4, 16, 2), (8, 32, 4), (4, 1, 2), (8, 512, 4)])
def test_hidden_retrouve_depuis_le_nombre_de_parametres(dims):
    n_in, h, n_out = dims
    assert hidden_from_n_params(n_params(n_in, h, n_out), n_in, n_out) == h


def test_hidden_impossible_refuse():
    """Un vecteur LunarLander (420 poids) ne correspond à aucun réseau CartPole 4-h-2."""
    with pytest.raises(ValueError):
        hidden_from_n_params(420, 4, 2)


def test_train_sauvegarde_puis_demo_rejoue(tmp_path):
    poids = tmp_path / "sous_dossier" / "ga.npy"
    courbe = tmp_path / "ga.csv"
    result = train.main(["--method", "ga", "--budget", "20000", "--hidden", "8",
                         "--save", str(poids), "--log", str(courbe)])
    assert result.steps_used <= 20_000
    assert courbe.exists()
    assert np.array_equal(np.load(poids), result.params)
    # La démo retrouve seule la taille cachée (8) à partir du fichier de poids.
    scores = demo.main(["--params", str(poids), "--episodes", "2", "--no-render"])
    assert len(scores) == 2


def test_methode_inconnue_refusee():
    with pytest.raises(SystemExit):   # argparse refuse et quitte
        train.main(["--method", "inconnue"])


def test_demo_refuse_des_poids_d_un_autre_environnement(tmp_path):
    poids = tmp_path / "lunar.npy"
    np.save(poids, np.zeros(n_params(8, 32, 4)))
    with pytest.raises(ValueError):
        demo.main(["--env", "CartPole-v1", "--params", str(poids), "--no-render"])
