"""Tests de l'agrégation des courbes multi-seeds (sans lancer d'entraînement)."""

import numpy as np
import pytest

from nograd.plots import aggregate, load_curves, plot_learning_curves, step_hold
from nograd.training import CurveLogger


def test_step_hold_garde_la_derniere_valeur_connue():
    steps, reward = np.array([10, 20, 30]), np.array([1.0, 2.0, 3.0])
    out = step_hold(steps, reward, np.array([0, 10, 15, 20, 35]))
    np.testing.assert_array_equal(out[1:], [1.0, 1.0, 2.0, 3.0])
    assert np.isnan(out[0])  # avant le 1er point : pas de valeur inventée


def test_moyenne_et_ecart_type_entre_seeds():
    curves = [
        {"steps": np.array([0, 100]), "reward": np.array([0.0, 10.0])},
        {"steps": np.array([0, 50, 120]), "reward": np.array([2.0, 4.0, 20.0])},
    ]
    grid, mean, std = aggregate(curves, n_points=3)
    np.testing.assert_array_equal(grid, [0, 50, 100])  # s'arrête au plus court (100)
    # à 50 pas : la seed 1 vaut encore 0 (son point de 0 pas), la seed 2 vaut 4
    np.testing.assert_allclose(mean, [1.0, 2.0, 7.0])
    np.testing.assert_allclose(std, [1.0, 2.0, 3.0])


def _fake_run(dir_, method, seed, points, mode="dense"):
    path = dir_ / f"{method}_CartPole-v1_{mode}_h16_s{seed}.csv"
    with CurveLogger(path, method, "CartPole-v1", mode, 16, seed) as log:
        for s, r in points:
            log.log(s, r)


def test_chargement_et_figure(tmp_path):
    for seed in range(3):
        _fake_run(tmp_path, "ga", seed, [(100, 10.0 + seed), (200, 50.0)])
        _fake_run(tmp_path, "ppo", seed, [(64, 20.0), (256, 30.0)])
    _fake_run(tmp_path, "random", 0, [])                 # courbe vide : ignorée
    _fake_run(tmp_path, "ga", 9, [(100, 1.0)], "binary")  # autre mode : ignorée
    groups = load_curves(tmp_path, "CartPole-v1", "dense")
    assert sorted(groups) == ["ga", "ppo"]
    assert len(groups["ga"]) == 3

    import matplotlib
    matplotlib.use("Agg")
    ax = plot_learning_curves(tmp_path, "CartPole-v1")
    assert len(ax.get_lines()) == 2

    with pytest.raises(ValueError):
        plot_learning_curves(tmp_path, "LunarLander-v3")


def test_resume_des_scores_finaux(tmp_path):
    from nograd.plots import plot_reward_modes, read_final_scores, summarize_final_scores
    from nograd.verifier import FINAL_COLUMNS
    path = tmp_path / "final_scores.csv"
    lines = [",".join(FINAL_COLUMNS)]
    for seed, score in enumerate([100.0, 200.0, 300.0]):
        lines.append(f"ga,LunarLander-v3,dense,32,{seed},3000000,{score},10.0,100")
    lines.append("ppo,LunarLander-v3,binary,32,0,2990000,-50.0,5.0,100")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = read_final_scores(path)
    summary = summarize_final_scores(rows)
    ga = next(s for s in summary if s["method"] == "ga")
    assert ga["n_seeds"] == 3 and ga["mean"] == 200.0 and ga["max"] == 300.0
    assert ga["std"] == pytest.approx(np.std([100, 200, 300]))

    import matplotlib
    matplotlib.use("Agg")
    ax = plot_reward_modes(rows, "LunarLander-v3")
    assert len(ax.patches) == 2  # une barre par (méthode, mode) présent
