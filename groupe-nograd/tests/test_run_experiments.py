"""Smoke test de la grille d'expériences : toutes les méthodes, budget minuscule (< 1 min)."""

import csv
import json

import numpy as np
import pytest

from nograd.run_experiments import build_grid, main, verify_runs


def test_grille_methode_env_seed():
    grid = build_grid(["ga", "ppo"], ["CartPole-v1", "LunarLander-v3"], ["dense"], None, [0, 1])
    assert len(grid) == 2 * 2 * 2
    assert {s.budget_steps for s in grid if s.env_id == "LunarLander-v3"} == {3_000_000}
    assert {s.hidden_size for s in grid if s.env_id == "CartPole-v1"} == {16}
    # même budget pour toutes les méthodes d'un même env : comparaison équitable
    assert len({(s.env_id, s.budget_steps) for s in grid}) == 2


def test_methode_inconnue_refusee():
    with pytest.raises(ValueError):
        build_grid(["sgd"], ["CartPole-v1"], ["dense"], None, [0])


def test_smoke_toutes_les_methodes(tmp_path, capsys):
    args = ["--methods", "ga", "cmaes", "ppo", "random", "--envs", "CartPole-v1",
            "--reward-modes", "dense", "binary", "--seeds", "0", "--budget", "1500",
            "--out", str(tmp_path)]
    results = main(args)
    assert len(results) == 4 * 2
    for meta in results:
        assert meta["steps_used"] <= meta["budget_steps"] == 1500
        assert meta["n_params"] == 114
        params = np.load(tmp_path / meta["params_file"])
        assert params.shape == (114,)
        saved = json.loads((tmp_path / "runs" / f"{meta['method']}_CartPole-v1_"
                            f"{meta['reward_mode']}_h16_s0.json").read_text(encoding="utf-8"))
        assert saved == meta
        assert (tmp_path / meta["curve_file"]).exists()

    # relancer : rien à refaire (reprise après interruption)
    assert main(args) == []
    assert "0 à lancer" in capsys.readouterr().out

    # le vérificateur a écrit une ligne par run, sans doublon après la relance
    with open(tmp_path / "final_scores.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * 2
    assert {r["n_test_episodes"] for r in rows} == {"100"}


def test_verificateur_refuse_un_run_triche(tmp_path):
    """Un .json qui annonce plus de pas que le budget est exclu de final_scores.csv."""
    main(["--methods", "random", "--envs", "CartPole-v1", "--seeds", "0", "1",
          "--out", str(tmp_path)])
    meta_file = tmp_path / "runs" / "random_CartPole-v1_dense_h16_s1.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["steps_used"] = meta["budget_steps"] + 1
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    accepted, refused = verify_runs(tmp_path)
    assert accepted == 1
    assert len(refused) == 1 and "s1" in refused[0]


def test_runs_ecrits_sous_windows_se_relisent(tmp_path):
    """Un .json écrit sous Windows (chemin avec « \\ ») est quand même vérifié ailleurs."""
    main(["--methods", "random", "--envs", "CartPole-v1", "--seeds", "0", "--out", str(tmp_path)])
    meta_file = tmp_path / "runs" / "random_CartPole-v1_dense_h16_s0.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert "\\" not in meta["params_file"]
    meta["params_file"] = meta["params_file"].replace("/", "\\")
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    assert verify_runs(tmp_path) == (1, [])
