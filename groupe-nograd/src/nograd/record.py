"""Enregistrer un agent en GIF : la vidéo de secours (plan B) de la démo de soutenance.

Exemples (depuis groupe-nograd/) :
    python -m nograd.record --params outputs/params/cmaes_LunarLander-v3_dense_h32_s0.npy \\
        --env LunarLander-v3 --out outputs/figures/demo_lunar.gif
    python -m nograd.record --env LunarLander-v3 --out outputs/figures/avant.gif   # poids aléatoires

L'épisode est joué sur une graine de test (>= 10 000), jamais vue à l'entraînement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from nograd.envs import env_dims, make_env
from nograd.evaluate import VERIFIER_SEED_START
from nograd.policy import MLPPolicy, hidden_from_n_params, init_params


def record_gif(params: np.ndarray, env_id: str, out: str | Path,
               seed: int = VERIFIER_SEED_START, every: int = 2, fps: int = 30,
               max_frames: int = 600) -> float:
    """Joue un épisode, l'enregistre en GIF (1 image sur `every`) ; renvoie le score (dense)."""
    n_in, n_out = env_dims(env_id)
    hidden = hidden_from_n_params(params.size, n_in, n_out)
    policy = MLPPolicy(params, n_in, hidden, n_out)
    env = make_env(env_id, "dense", render_mode="rgb_array")
    frames, total, done, t = [], 0.0, False, 0
    try:
        obs, _ = env.reset(seed=seed)
        while not done:
            if t % every == 0 and len(frames) < max_frames:
                frames.append(Image.fromarray(env.render()))
            obs, reward, terminated, truncated, _ = env.step(policy.act(obs))
            total += float(reward)
            done = terminated or truncated
            t += 1
        frames.append(Image.fromarray(env.render()))
    finally:
        env.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(1000 * every / fps), loop=0, optimize=True)
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Enregistrer un agent en GIF.")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--params", default=None, help="poids .npy (défaut : réseau aléatoire)")
    parser.add_argument("--hidden", type=int, default=32, help="taille si --params absent")
    parser.add_argument("--seed", type=int, default=VERIFIER_SEED_START)
    parser.add_argument("--out", required=True, help="fichier .gif")
    args = parser.parse_args(argv)

    if args.params:
        params = np.load(args.params)
    else:
        n_in, n_out = env_dims(args.env)
        params = init_params(n_in, args.hidden, n_out, np.random.default_rng(0))
    score = record_gif(params, args.env, args.out, seed=args.seed)
    print(f"{args.out} : score de l'épisode = {score:.1f}")


if __name__ == "__main__":
    main()
