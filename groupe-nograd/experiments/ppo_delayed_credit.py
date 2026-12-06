"""PPO en récompense retardée : le problème vient-il de l'attribution du crédit ?

Constat (grille principale) : sur CartPole en mode `delayed`, PPO avec les
hyperparamètres du Zoo (gamma = 0.98, gae_lambda = 0.8) s'effondre à ~9 pas,
pire que le hasard, alors que le GA et CMA-ES ne voient aucune différence.

Hypothèse : toute la récompense arrive au pas où le bâton tombe. Avec
gamma < 1 et lambda < 1, PPO crédite surtout les DERNIÈRES actions de
l'épisode, c'est-à-dire celles qui ont fait tomber le bâton, et les renforce.

Test : on refait l'entraînement avec gamma = 1 et gae_lambda = 1 (retours de
Monte-Carlo) : chaque action est alors créditée du score total de l'épisode,
comme dans l'évolution. Si l'hypothèse est juste, PPO réapprend.

Résultat obtenu (200 000 pas, 2 seeds, aperçu sur 20 épisodes de test) :
    zoo                        -> ~9 (grille principale, 5 seeds, 500 000 pas)
    gamma = 0.98, lambda = 1   -> 42 et 32   (toujours bloqué)
    gamma = 1,    lambda = 1   -> 171 et 123 (réapprend, plus lentement qu'en dense)

Lancer (depuis groupe-nograd/, ~2 min) :
    python experiments/ppo_delayed_credit.py
"""

from concurrent.futures import ProcessPoolExecutor

from nograd.ppo_baseline import PPOConfig, train
from nograd.train import preview_score

BUDGET = 200_000
VARIANTS = {
    "zoo (gamma=0.98, lambda=0.8)": {},
    "lambda=1": {"gae_lambda": 1.0},
    "gamma=1, lambda=1": {"gamma": 1.0, "gae_lambda": 1.0},
}


def run(job: tuple[str, int]) -> tuple[str, int, float]:
    name, seed = job
    result = train("CartPole-v1", BUDGET, seed, 16, "delayed",
                   config=PPOConfig(overrides=VARIANTS[name]))
    return name, seed, preview_score(result.params, "CartPole-v1", 16, n_episodes=20)


if __name__ == "__main__":
    jobs = [(name, seed) for name in VARIANTS for seed in (0, 1)]
    with ProcessPoolExecutor() as pool:
        for name, seed, score in pool.map(run, jobs):
            print(f"{name:<30} seed {seed} : {score:6.1f}")
