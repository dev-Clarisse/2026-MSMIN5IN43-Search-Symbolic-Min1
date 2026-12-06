"""Grille d'expériences : méthode x environnement x mode de récompense x taille x seed.

Chaque run appelle la fonction `train` commune (CONVENTIONS.md §4) de la méthode,
avec le MÊME budget de pas d'environnement pour toutes les méthodes, puis
sauvegarde trois fichiers (étiquette <tag> = <method>_<env>_<mode>_h<hidden>_s<seed>) :

    outputs/curves/<tag>.csv   courbe d'apprentissage (format commun, §8)
    outputs/params/<tag>.npy   poids finaux (vecteur plat, format §3)
    outputs/runs/<tag>.json    méta-données du run : budget, pas consommés, durée...

Les scores finaux ne viennent PAS de l'entraînement. Une fois la grille
finie, `verify_runs` relit sur le disque chaque run terminé (.json + .npy),
le passe au vérificateur indépendant (verifier.py : budget, taille du
vecteur, 100 épisodes de test neufs) et réécrit entièrement
outputs/final_scores.csv. Un run refusé par le vérificateur n'y figure pas.

Un run dont le .json existe déjà n'est pas relancé (sauf --force) : on peut
interrompre le script puis le relancer, il reprend là où il en était.

Exemples (depuis groupe-nograd/) :
    python -m nograd.run_experiments --methods ga ppo random --envs CartPole-v1
    python -m nograd.run_experiments --methods ga ppo --envs LunarLander-v3 --workers 4
    python -m nograd.run_experiments --methods ga ppo --envs CartPole-v1 LunarLander-v3 \\
        --reward-modes dense delayed binary
    python -m nograd.run_experiments --methods ppo --envs CartPole-v1 --seeds 0 --budget 20000
    python -m nograd.run_experiments --verify-only      # recalculer final_scores.csv seulement
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from nograd.envs import DEFAULT_HIDDEN, REWARD_MODES
from nograd.train import METHODS
from nograd.training import TrainResult
from nograd.verifier import VerificationError, append_final_score, verify

# Budgets de départ (CONVENTIONS.md §5), identiques pour toutes les méthodes.
DEFAULT_BUDGET = {"CartPole-v1": 500_000, "LunarLander-v3": 3_000_000}
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


@dataclass(frozen=True)
class RunSpec:
    """Un point de la grille."""

    method: str
    env_id: str
    reward_mode: str
    hidden_size: int
    seed: int
    budget_steps: int

    @property
    def tag(self) -> str:
        return (f"{self.method}_{self.env_id}_{self.reward_mode}"
                f"_h{self.hidden_size}_s{self.seed}")


def build_grid(methods: list[str], envs: list[str], reward_modes: list[str],
               hiddens: list[int] | None, seeds: list[int],
               budget: int | None = None) -> list[RunSpec]:
    """Liste des runs à faire. `hiddens=None` : taille par défaut de chaque env."""
    grid = []
    for env_id, method, mode in product(envs, methods, reward_modes):
        if method not in METHODS:
            raise ValueError(f"méthode inconnue : {method!r} (connues : {sorted(METHODS)})")
        if mode not in REWARD_MODES:
            raise ValueError(f"mode de récompense inconnu : {mode!r}")
        sizes = hiddens or [DEFAULT_HIDDEN[env_id]]
        steps = budget if budget is not None else DEFAULT_BUDGET[env_id]
        for hidden, seed in product(sizes, seeds):
            grid.append(RunSpec(method, env_id, mode, hidden, seed, steps))
    return grid


def run_one(spec: RunSpec, out_dir: str | Path) -> dict:
    """Entraîne un run et écrit ses trois fichiers ; renvoie ses méta-données."""
    out = Path(out_dir)
    curve = out / "curves" / f"{spec.tag}.csv"
    params_file = out / "params" / f"{spec.tag}.npy"
    meta_file = out / "runs" / f"{spec.tag}.json"
    for p in (curve, params_file, meta_file):
        p.parent.mkdir(parents=True, exist_ok=True)

    result = METHODS[spec.method](spec.env_id, spec.budget_steps, spec.seed,
                                  spec.hidden_size, spec.reward_mode, str(curve))
    np.save(params_file, result.params)
    meta = {
        **asdict(spec),
        "steps_used": int(result.steps_used),
        "wall_time_s": round(float(result.wall_time_s), 3),
        "n_params": int(result.params.size),
        # chemins en « / » sur tous les systèmes : des résultats produits sous Windows
        # se relisent ailleurs (et inversement)
        "params_file": params_file.relative_to(out).as_posix(),
        "curve_file": curve.relative_to(out).as_posix(),
    }
    # Le .json est écrit EN DERNIER : s'il existe, le run est complet.
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def is_done(spec: RunSpec, out_dir: str | Path) -> bool:
    return (Path(out_dir) / "runs" / f"{spec.tag}.json").exists()


def run_grid(grid: list[RunSpec], out_dir: str | Path, workers: int = 1,
             force: bool = False) -> list[dict]:
    """Lance tous les runs pas encore faits, en parallèle sur `workers` processus."""
    todo = [s for s in grid if force or not is_done(s, out_dir)]
    print(f"{len(grid)} runs dans la grille, {len(grid) - len(todo)} déjà faits, "
          f"{len(todo)} à lancer ({workers} en parallèle)")
    results = []
    if workers <= 1:
        for spec in todo:
            results.append(run_one(spec, out_dir))
            _report(results[-1], len(results), len(todo))
        return results
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, spec, out_dir): spec for spec in todo}
        for fut in as_completed(futures):
            results.append(fut.result())
            _report(results[-1], len(results), len(todo))
    return results


def _report(meta: dict, i: int, n: int) -> None:
    print(f"[{i}/{n}] {meta['method']:>6} {meta['env_id']} {meta['reward_mode']} "
          f"h={meta['hidden_size']} s={meta['seed']} : {meta['steps_used']:,} pas, "
          f"{meta['wall_time_s']:.0f} s")


def verify_runs(out_dir: str | Path) -> tuple[int, list[str]]:
    """Passe tous les runs terminés au vérificateur ; réécrit final_scores.csv.

    Renvoie (nombre de runs acceptés, messages des runs refusés).
    """
    out = Path(out_dir)
    final = out / "final_scores.csv"
    final.unlink(missing_ok=True)  # réécrit en entier : pas de doublon d'une exécution à l'autre
    accepted, refused = 0, []
    for meta_file in sorted((out / "runs").glob("*.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        params_file = meta["params_file"].replace("\\", "/")  # runs écrits avant la correction
        result = TrainResult(params=np.load(out / params_file),
                             steps_used=meta["steps_used"], wall_time_s=meta["wall_time_s"])
        try:
            verified = verify(result, meta["env_id"], meta["hidden_size"], meta["budget_steps"])
        except VerificationError as err:
            refused.append(f"{meta_file.stem} : {err}")
            continue
        append_final_score(final, meta["method"], meta["env_id"], meta["reward_mode"],
                           meta["hidden_size"], meta["seed"], meta["steps_used"], verified)
        accepted += 1
    return accepted, refused


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description="Grille d'expériences NoGrad.")
    parser.add_argument("--methods", nargs="+", default=["ga", "cmaes", "ppo", "random"],
                        choices=sorted(METHODS))
    parser.add_argument("--envs", nargs="+", default=["CartPole-v1"],
                        choices=sorted(DEFAULT_BUDGET))
    parser.add_argument("--reward-modes", nargs="+", default=["dense"], choices=REWARD_MODES)
    parser.add_argument("--hidden", nargs="+", type=int, default=None,
                        help="tailles cachées (défaut : 16 CartPole, 32 LunarLander)")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--budget", type=int, default=None,
                        help="budget en pas, pour tous les envs (défaut : 500k CartPole, 3M LunarLander)")
    parser.add_argument("--workers", type=int, default=1, help="runs en parallèle")
    parser.add_argument("--out", default="outputs", help="dossier de sortie")
    parser.add_argument("--force", action="store_true", help="relancer même les runs déjà faits")
    parser.add_argument("--verify-only", action="store_true",
                        help="ne rien entraîner : seulement recalculer final_scores.csv")
    args = parser.parse_args(argv)

    results = []
    if not args.verify_only:
        grid = build_grid(args.methods, args.envs, args.reward_modes, args.hidden,
                          args.seeds, args.budget)
        results = run_grid(grid, args.out, args.workers, args.force)
    accepted, refused = verify_runs(args.out)
    print(f"vérificateur : {accepted} runs acceptés -> {Path(args.out) / 'final_scores.csv'}")
    for msg in refused:
        print(f"  REFUSÉ {msg}")
    return results


if __name__ == "__main__":
    main()
