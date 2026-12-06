"""Courbes d'apprentissage multi-seeds : moyenne ± écart-type en fonction du budget.

Les méthodes n'écrivent pas leur courbe aux mêmes nombres de pas (une ligne par
génération pour le GA et CMA-ES, par rollout pour PPO, et les générations n'ont
pas toutes la même longueur). Pour moyenner les seeds, on lit donc chaque
courbe sur une grille commune de pas : à x pas, une seed vaut la DERNIÈRE
valeur qu'elle a écrite avant x (aucune interpolation : on n'invente pas de
point). La moyenne n'est tracée qu'à partir du moment où toutes les seeds ont
au moins un point.

Attention en lisant les figures : `train_reward` n'a pas le même sens pour
toutes les méthodes (meilleur individu de la génération pour le GA et CMA-ES,
moyenne des derniers épisodes de la politique stochastique pour PPO). Ces
courbes montrent la VITESSE d'apprentissage ; la comparaison des scores finaux
se fait sur ceux du vérificateur.

Exemple (depuis groupe-nograd/) :
    python -m nograd.plots --env CartPole-v1 --save outputs/figures/cartpole.png
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_curve(path: str | Path) -> dict:
    """Lit un CSV de courbe ; renvoie ses champs fixes + tableaux steps / reward."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"courbe vide : {path}")
    first = rows[0]
    return {
        "method": first["method"], "env": first["env"], "reward_mode": first["reward_mode"],
        "hidden_size": int(first["hidden_size"]), "seed": int(first["seed"]),
        "steps": np.array([int(r["env_steps"]) for r in rows]),
        "reward": np.array([float(r["train_reward"]) for r in rows]),
    }


def step_hold(steps: np.ndarray, reward: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Valeur de la courbe à chaque point de `grid` : dernier point écrit avant (NaN avant le 1er)."""
    idx = np.searchsorted(steps, grid, side="right") - 1
    out = np.full(grid.shape, np.nan)
    ok = idx >= 0
    out[ok] = reward[idx[ok]]
    return out


def aggregate(curves: list[dict], n_points: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moyenne et écart-type entre seeds sur une grille commune ; renvoie (grid, mean, std).

    La grille s'arrête au plus petit dernier point des seeds : on ne prolonge
    pas une seed au-delà de ce qu'elle a vraiment consommé.
    """
    if not curves:
        raise ValueError("aucune courbe à agréger")
    end = min(int(c["steps"][-1]) for c in curves)
    grid = np.linspace(0, end, n_points)
    values = np.vstack([step_hold(c["steps"], c["reward"], grid) for c in curves])
    complete = ~np.isnan(values).any(axis=0)  # toutes les seeds ont un point
    grid, values = grid[complete], values[:, complete]
    return grid, values.mean(axis=0), values.std(axis=0)


def load_curves(curve_dir: str | Path, env: str, reward_mode: str = "dense",
                hidden_size: int | None = None) -> dict[str, list[dict]]:
    """Courbes d'un env / mode (/ taille), regroupées par méthode."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(Path(curve_dir).glob("*.csv")):
        try:
            c = read_curve(path)
        except ValueError:
            continue  # run sans point (ex. baseline "random") : rien à tracer
        if c["env"] == env and c["reward_mode"] == reward_mode and \
                (hidden_size is None or c["hidden_size"] == hidden_size):
            groups[c["method"]].append(c)
    return dict(groups)


def plot_learning_curves(curve_dir: str | Path, env: str, reward_mode: str = "dense",
                         hidden_size: int | None = None, ax=None):
    """Trace une courbe moyenne ± écart-type par méthode ; renvoie l'axe matplotlib."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    groups = load_curves(curve_dir, env, reward_mode, hidden_size)
    if not groups:
        raise ValueError(f"aucune courbe pour {env} / {reward_mode} dans {curve_dir}")
    for method, curves in sorted(groups.items()):
        grid, mean, std = aggregate(curves)
        line, = ax.plot(grid, mean, label=f"{method} ({len(curves)} seeds)")
        ax.fill_between(grid, mean - std, mean + std, color=line.get_color(), alpha=0.2)
    title = f"{env}, récompense {reward_mode}"
    if hidden_size is not None:
        title += f", h = {hidden_size}"
    ax.set(title=title, xlabel="pas d'environnement consommés",
           ylabel="récompense d'entraînement (moyenne ± écart-type)")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def read_final_scores(path: str | Path) -> list[dict]:
    """Lit outputs/final_scores.csv (écrit par le vérificateur)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["hidden_size"], r["seed"] = int(r["hidden_size"]), int(r["seed"])
        r["steps_used"] = int(r["steps_used"])
        r["test_mean"], r["test_std"] = float(r["test_mean"]), float(r["test_std"])
    return rows


def summarize_final_scores(rows: list[dict]) -> list[dict]:
    """Une ligne par (env, méthode, mode, taille) : moyenne et écart-type ENTRE seeds.

    On annonce la moyenne des seeds, jamais le meilleur run (piège n° 3 de la fiche).
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["env"], r["method"], r["reward_mode"], r["hidden_size"])].append(r)
    summary = []
    for (env, method, mode, hidden), runs in sorted(groups.items()):
        scores = np.array([r["test_mean"] for r in runs])
        summary.append({
            "env": env, "method": method, "reward_mode": mode, "hidden_size": hidden,
            "n_seeds": len(runs), "mean": float(scores.mean()), "std": float(scores.std()),
            "min": float(scores.min()), "max": float(scores.max()),
            "max_steps_used": max(r["steps_used"] for r in runs),
        })
    return summary


def plot_reward_modes(rows: list[dict], env: str, ax=None, modes=("dense", "delayed", "binary")):
    """Barres : score de test (vérificateur) par méthode et par mode de récompense d'entraînement.

    Les points noirs sont les seeds une par une : on voit la dispersion.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    summary = [s for s in summarize_final_scores(rows) if s["env"] == env]
    methods = sorted({s["method"] for s in summary})
    modes = [m for m in modes if any(s["reward_mode"] == m for s in summary)]
    width = 0.8 / max(len(modes), 1)
    for j, mode in enumerate(modes):
        labelled = False
        for i, method in enumerate(methods):
            s = next((s for s in summary if s["method"] == method and s["reward_mode"] == mode), None)
            if s is None:
                continue
            x = i + (j - (len(modes) - 1) / 2) * width
            ax.bar(x, s["mean"], width, yerr=s["std"], capsize=3, color=f"C{j}",
                   label=None if labelled else mode)
            labelled = True
            seeds = [r["test_mean"] for r in rows if r["env"] == env
                     and r["method"] == method and r["reward_mode"] == mode]
            ax.scatter([x] * len(seeds), seeds, s=8, color="black", zorder=3)
    ax.set_xticks(range(len(methods)), methods)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(title=f"{env} : score de test selon la récompense d'entraînement",
           ylabel="score de test (récompense dense, 100 épisodes)")
    ax.legend(title="entraîné en")
    ax.grid(alpha=0.3, axis="y")
    return ax


def main(argv: list[str] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Courbes d'apprentissage multi-seeds.")
    parser.add_argument("--curves", default="outputs/curves")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--reward-mode", default="dense")
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--save", required=True, help="fichier image (.png, .pdf)")
    args = parser.parse_args(argv)

    ax = plot_learning_curves(args.curves, args.env, args.reward_mode, args.hidden)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    print(f"figure sauvegardée dans {path}")


if __name__ == "__main__":
    main()
