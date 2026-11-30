# Règles communes du groupe NoGrad

Ce document fixe les règles que **tout le code du projet respecte**. Il existe pour que nos trois méthodes (GA, CMA-ES, PPO) soient **comparables honnêtement** et pour qu'on puisse travailler en parallèle sans se marcher dessus.

Une règle ne change que si les trois membres sont d'accord. Le changement passe par une PR qui modifie ce fichier.

---

## 1. Environnement de travail

- Python 3.11 à 3.13, dans un environnement virtuel `.venv/` à la racine de `groupe-nograd/` (déjà ignoré par Git).
- Installation : `pip install -r requirements.txt`. Les versions sont **figées**. Pour en ajouter ou en changer une, on prévient le groupe.
- Avant de commencer, chacune vérifie que les deux environnements se lancent :
  ```bash
  python -c "import gymnasium as gym; gym.make('CartPole-v1'); gym.make('LunarLander-v3'); print('OK')"
  ```

## 2. Environnements

| Rôle | Environnement | Entrées | Actions |
|---|---|---|---|
| Principal (rapide, pour développer) | `CartPole-v1` | 4 | 2 (discret) |
| Secondaire (plus dur) | `LunarLander-v3` | 8 | 4 (discret) |

On crée **toujours** un environnement via `nograd.envs.make_env(env_id, reward_mode)`, jamais avec `gym.make` directement dans les algorithmes. C'est ce qui garantit que tout le monde utilise les mêmes wrappers.

### Modes de récompense (`reward_mode`)

| Mode | Définition |
|---|---|
| `"dense"` | Récompense d'origine de gymnasium, à chaque pas. |
| `"delayed"` | 0 à chaque pas, puis la **somme** des récompenses d'origine au dernier pas de l'épisode. Le score total de l'épisode est inchangé. |
| `"binary"` | 0 à chaque pas, puis 1 au dernier pas si l'épisode est réussi, sinon 0. Réussi = 500 pas tenus pour CartPole, score d'origine ≥ 200 pour LunarLander. |

On s'attend à ce que `delayed` ne change rien pour l'évolution, qui ne voit que le score total de l'épisode, mais gêne PPO, qui doit deviner quelle action a mérité la récompense. C'est l'hypothèse à tester.

## 3. Le réseau : une seule architecture pour les 3 méthodes

- **MLP à une couche cachée**, activation **tanh**, avec biais.
- Action choisie = **argmax** des sorties (politique déterministe).
- Taille cachée par défaut : **16** pour CartPole, **32** pour LunarLander. L'étude de passage à l'échelle fait varier cette taille (8, 32, 128, 512).

### Format des poids : un vecteur NumPy plat

Tous les algorithmes manipulent les poids sous forme d'**un seul vecteur `np.ndarray` 1D en `float64`**, dans cet ordre :

```
[ W1 (entrées × cachés), b1 (cachés), W2 (cachés × sorties), b2 (sorties) ]
```

Les matrices sont aplaties ligne par ligne (`reshape` NumPy par défaut, ordre C).

Nombre de paramètres = `(entrées + 1) × cachés + (cachés + 1) × sorties`

- CartPole 4-16-2 → **114** paramètres
- LunarLander 8-32-4 → **420** paramètres

### PPO

PPO utilise `policy_kwargs=dict(net_arch=dict(pi=[h], vf=[h]), activation_fn=torch.nn.Tanh)`. Son réseau « acteur » a alors **exactement** la même forme que notre MLP (vérifié : 114 paramètres sur CartPole avec h = 16).

À la fin de l'entraînement, on **convertit les poids de l'acteur PPO dans notre format de vecteur plat**. Attention : PyTorch stocke les poids en `(sorties, entrées)`, il faut donc les **transposer**. Ainsi, les trois méthodes sont évaluées par le même code.

À dire honnêtement en soutenance : PPO entraîne en plus un réseau « critique » (`vf`), que nos méthodes évolutionnaires n'ont pas.

## 4. Interface commune

Fichiers du paquet `src/nograd/` :

| Fichier | Contenu | Responsable |
|---|---|---|
| `policy.py` | `n_params(...)`, `MLPPolicy` (vecteur plat → action) | Clarisse |
| `envs.py` | `make_env(env_id, reward_mode)`, wrappers de récompense | Clarisse |
| `evaluate.py` | `evaluate(params, ...)` = fitness + compteur de pas | Clarisse |
| `ga.py` | algorithme génétique | Clarisse |
| `cmaes.py` | CMA-ES (et `openai_es.py` en bonus) | Laeticia |
| `verifier.py` | évaluation indépendante finale | Laeticia |
| `ppo_baseline.py` | PPO SB3 + conversion des poids | Georgette |
| `baselines.py` | politique aléatoire | Georgette |
| `run_experiments.py` | lance la grille méthode × env × seed | Georgette |

### La fonction d'entraînement

**Chaque méthode** expose exactement cette signature :

```python
def train(
    env_id: str,            # "CartPole-v1" ou "LunarLander-v3"
    budget_steps: int,      # nombre maximal de pas d'environnement
    seed: int,              # graine de l'expérience
    hidden_size: int,       # taille de la couche cachée
    reward_mode: str = "dense",
    log_path: str | None = None,   # CSV de la courbe d'apprentissage
) -> TrainResult: ...
```

```python
@dataclass
class TrainResult:
    params: np.ndarray      # meilleur vecteur de poids trouvé (format section 3)
    steps_used: int         # pas d'environnement réellement consommés (≤ budget_steps)
    wall_time_s: float      # durée de l'entraînement
```

### La fitness

`evaluate(params, env_id, hidden_size, n_episodes, seed, reward_mode)` renvoie `(score_moyen, pas_consommés)`.

- Score = moyenne de la **récompense reçue** (selon `reward_mode`) sur `n_episodes` épisodes.
- Valeur par défaut : `n_episodes = 5`.

## 5. Le budget : la règle la plus importante

> **On compare les méthodes à nombre de pas d'environnement égal, jamais à nombre de générations ou d'itérations égal.**

- **Chaque** appel à `env.step()` pendant l'entraînement compte dans le budget. Cela inclut l'évaluation de tous les individus d'une population.
- Un algorithme s'arrête dès que `steps_used ≥ budget_steps`.
- Budgets de départ, à réajuster ensemble en S3 après les premiers essais : **CartPole 500 000 pas**, **LunarLander 3 000 000 pas**.

## 6. Graines (reproductibilité)

- Graines d'expérience : **0, 1, 2, 3, 4** (5 seeds par configuration).
- Toute source d'aléa est dérivée de la graine :
  - NumPy : `rng = np.random.default_rng(seed)`. **Pas** de `np.random.seed` global.
  - Environnement : `env.reset(seed=...)` avec des graines tirées de `rng`.
  - SB3 : `PPO(..., seed=seed)`.
  - `cma` : option `{'seed': seed + 1}`. ⚠️ Dans `cma`, une seed égale à **0 signifie « aléatoire »**, d'où le `+ 1`.
- **Graines d'épisode ≥ 10 000 réservées au vérificateur.** Elles ne doivent jamais servir pendant l'entraînement.

## 7. Le vérificateur indépendant

`verifier.py` est la **seule source** des scores finaux annoncés (README, slides).

- Il ré-évalue le vecteur `params` final sur **100 épisodes**, avec les graines 10 000 à 10 099 et la récompense **dense d'origine**. On veut savoir si l'agent réussit vraiment la tâche, quel que soit le mode utilisé pendant l'entraînement.
- Il refuse un résultat dont `steps_used > budget_steps`.
- Il recompte lui-même le nombre de paramètres et refuse un vecteur de mauvaise taille.

## 8. Format des résultats (CSV)

Tous les fichiers de résultats vont dans `outputs/` (ignoré par Git : on ne committe pas les gros résultats bruts).

**Courbe d'apprentissage** (`outputs/curves/<method>_<env>_<mode>_h<hidden>_s<seed>.csv`), une ligne par génération ou mise à jour :

```
method,env,reward_mode,hidden_size,seed,env_steps,wall_time_s,train_reward
```

`train_reward` = score du meilleur individu de la génération (GA, CMA-ES), ou `ep_rew_mean` de SB3 (PPO).

**Scores finaux** (`outputs/final_scores.csv`), une ligne par run, écrite par le vérificateur :

```
method,env,reward_mode,hidden_size,seed,steps_used,test_mean,test_std,n_test_episodes
```

Valeurs de `method` : `ga`, `cmaes`, `openai_es`, `ppo`, `random`.

## 9. Git et collaboration

- **Branches** :
  - **`main` du fork** est la branche principale : elle contient le travail validé du groupe. On ne committe jamais directement dessus.
  - Chacune travaille sur sa propre branche, créée à partir de `main` : `cla/...`, `lae/...`, `geo/...` (ex. `lae/cmaes`).
- **Intégration** : une PR vers `main` **du fork** (pas vers le dépôt du cours), **relue et approuvée par une autre membre** avant fusion. Après chaque fusion, chacune fait `git checkout main` puis `git pull` avant de créer sa branche suivante. À la fin, une seule PR `main` du fork → dépôt du cours.
- **Commits** : petits et fréquents, chacune depuis **son propre compte GitHub**. Messages en français avec un préfixe : `feat:`, `fix:`, `test:`, `docs:`, `exp:` (pour une expérience). Exemple : `feat: mutation gaussienne dans le GA`.
- **Assistant IA** : si un agent (Claude, Copilot…) a aidé, on l'indique avec une ligne `Co-Authored-By:` dans le commit. On relit et on comprend tout ce qu'on committe.
- **Interdit** : modifier quoi que ce soit hors de `groupe-nograd/`, committer `.env`, `.venv/`, des modèles `.zip` ou des résultats lourds.

## 10. Code et tests

- Code dans `src/nograd/`, tests dans `tests/`. Chaque module a son fichier de test.
- **`pytest` doit passer avant toute PR.** Toute la suite tourne en moins de 1 minute : petits budgets dans les tests.
- On ne désactive ni ne supprime un test pour faire passer la CI.
- Annotations de type et docstrings (en français) sur les fonctions publiques.
- Pas de `print` pour suivre l'entraînement dans les modules : on écrit dans le CSV.
