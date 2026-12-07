# NoGrad : entraîner un réseau de neurones sans descente de gradient

Groupe **NoGrad** · sujet **C3 « Neuroévolution »** du catalogue MSMIN5IN43 (2026-2027).

Le nom est un clin d'œil à `torch.no_grad()` de PyTorch : on apprend les poids d'un réseau **sans rétropropagation**.

## Groupe

| Membre | Contribution principale |
|---|---|
| @dev-Clarisse | Socle commun (réseau, environnements, fitness et budget de pas), algorithme génétique et ses expériences, règles communes (`CONVENTIONS.md`), coordination Git |
| @leticiagaspar | CMA-ES, vérificateur indépendant, étude de passage à l'échelle de CMA-ES |
| @bbgeo1020 | Baseline PPO (même réseau, conversion des poids), baselines simples, grille d'expériences, courbes, notebook final, enregistrement GIF de la démo |

Le détail est dans la section [Répartition du travail](#répartition-du-travail).

## Sujet

- **Identifiant du catalogue :** C3, Neuroévolution (difficulté 3/5).
- **Problématique :** quand l'optimisation **sans gradient** (algorithme génétique, CMA-ES) reste-t-elle compétitive face à l'apprentissage par renforcement **avec gradient** (PPO), et quand décroche-t-elle ? On teste trois situations : un petit réseau, une récompense éparse (retardée ou binaire) et un réseau qui grossit.
- **MVP :** un même petit réseau (MLP à une couche cachée) contrôle un agent dans CartPole-v1 puis LunarLander-v3 ; ses poids sont entraînés de trois façons (GA, CMA-ES, PPO) **à budget égal en pas d'environnement**, sur 5 seeds, et tous les scores annoncés viennent d'un **vérificateur indépendant** qui rejoue la politique finale sur des épisodes jamais vus.

## Architecture

```text
                  CONVENTIONS.md : règles communes (réseau, budget, graines, formats)
                                         │
   envs.py ── make_env(env_id, reward_mode)   modes dense / delayed / binary
      │
   policy.py ── MLP tanh n_in-h-n_out, poids = UN vecteur NumPy plat
      │
   evaluate.py ── fitness = récompense moyenne sur k épisodes + StepBudget (compte chaque env.step)
      │
      ├── ga.py            algorithme génétique (troncature, élitisme, mutation gaussienne, croisement optionnel)
      ├── cmaes.py         CMA-ES (boucle ask/tell de la bibliothèque cma), option covariance diagonale
      ├── ppo_baseline.py  PPO de Stable-Baselines3, même réseau, acteur reconverti en vecteur plat
      └── baselines.py     réseau aléatoire non entraîné, actions au hasard, règle à la main (CartPole)
                 │
                 │  tous exposent  train(env_id, budget_steps, seed, hidden_size, reward_mode, log_path) -> TrainResult
                 ▼
   run_experiments.py ── grille méthode × env × mode × seed  →  outputs/curves, params, runs
                 │
                 ▼
   verifier.py ── refuse un budget dépassé ou un vecteur de mauvaise taille,
                  rejoue 100 épisodes neufs (graines 10 000 à 10 099, récompense dense)
                  →  outputs/final_scores.csv   (SEULE source des scores annoncés)
                 │
                 ▼
   plots.py + notebooks/resultats.ipynb ── courbes multi-seeds, tableaux, figures
   demo.py / record.py ── faire jouer un agent (fenêtre ou GIF de secours)
```

Choix principaux :

- **Une seule architecture pour les trois méthodes** : MLP à une couche cachée, activation tanh, action = argmax. 4-16-2 (114 poids) sur CartPole, 8-32-4 (420 poids) sur LunarLander. PPO utilise `net_arch=dict(pi=[h], vf=[h])` avec tanh : son acteur a exactement la même forme, et ses poids sont convertis dans notre format (avec transposition, PyTorch stockant les poids en sorties × entrées). Le même code évalue donc les trois méthodes. PPO entraîne en plus un critique, que l'évolution n'a pas.
- **Budget en pas d'environnement, jamais en générations** : chaque appel à `env.step()` pendant l'entraînement est compté, y compris l'évaluation de toute une population. Budgets : 500 000 pas (CartPole) et 3 000 000 pas (LunarLander).
- **Graines** : toute source d'aléa dérive de la graine de l'expérience (0 à 4). Les graines d'épisode ≥ 10 000 sont réservées au vérificateur.
- **Aucun service externe, aucune donnée** : uniquement des environnements simulés gymnasium (voir `data/README.md`).

## Installation

Prérequis : Python 3.11 ou plus récent (testé sous Python 3.13 / Windows et Python 3.14 / Linux sous WSL). Depuis le dossier `groupe-nograd/` :

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows (PowerShell)
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt  # dépendances aux versions figées
pip install -e .                 # installe le paquet `nograd` en mode éditable
```

Sous Linux, LunarLander (Box2D) se compile à l'installation et demande quelques paquets système :

```bash
sudo apt install -y python3-venv python3-dev swig build-essential
```

`pip install -e .` rend le paquet `nograd` (dossier `src/nograd/`) importable depuis n'importe quel script ou notebook, sans régler `PYTHONPATH`. Les modifications du code sont prises en compte sans réinstaller.

Vérification rapide : `python -c "import nograd, gymnasium as gym; gym.make('LunarLander-v3'); print('OK')"`

Le projet n'utilise aucune clé d'API : les variables de `.env.example` ne servent pas. Ne commitez jamais de `.env`.

## Utilisation

Toutes les commandes se lancent depuis `groupe-nograd/`. Les résultats vont dans `outputs/`, qui n'est pas versionné.

**Entraîner un réseau** avec une méthode (`ga`, `cmaes`, `ppo` ou `random`) et sauvegarder ses poids :

```bash
python -m nograd.train --method cmaes --env CartPole-v1 --budget 200000 --save outputs/cmaes_cartpole.npy
python -m nograd.train --method ga --env LunarLander-v3 --budget 3000000 --seed 1 \
    --log outputs/curves/ga_lunar_s1.csv --save outputs/ga_lunar_s1.npy
```

**Reproduire toute la comparaison** (3 méthodes + réseau aléatoire, 2 environnements, 3 modes de récompense, 5 seeds), puis passer chaque run au vérificateur :

```bash
python -m nograd.run_experiments --methods ga cmaes ppo random --envs CartPole-v1 LunarLander-v3 \
    --reward-modes dense delayed binary --workers 6
python -m nograd.run_experiments --verify-only     # recalculer seulement outputs/final_scores.csv
```

Un run déjà terminé n'est pas relancé : on peut interrompre puis reprendre. Ensuite, exécuter `notebooks/resultats.ipynb`, qui produit les tableaux et les figures dans `outputs/figures/`.

**Tracer des courbes** multi-seeds (moyenne ± écart-type en fonction des pas) :

```bash
python -m nograd.plots --env LunarLander-v3 --save outputs/figures/lunar.png
```

**Expériences complémentaires** :

```bash
python experiments/ga_tuning.py --list               # réglage du GA (voir résultats)
python experiments/ppo_delayed_credit.py             # PPO en récompense retardée (~2 min)
python experiments/cmaes_scaling.py --env CartPole-v1 --workers 8   # passage à l'échelle de CMA-ES
```

**Démo** : faire jouer un réseau dans une fenêtre, ou l'enregistrer en GIF (plan B de la soutenance) :

```bash
python -m nograd.demo --env LunarLander-v3 --params outputs/params/cmaes_LunarLander-v3_dense_h32_s0.npy
python -m nograd.demo                                  # CartPole, réseau aléatoire (avant apprentissage)
python -m nograd.demo --no-render                      # scores seuls, sans fenêtre
python -m nograd.record --env LunarLander-v3 --params outputs/params/cmaes_LunarLander-v3_dense_h32_s0.npy \
    --out outputs/figures/demo_lunar.gif
```

## Tests

```bash
python -m pytest -q
```

Résultat : **122 tests passent** (environ 20 s, budgets minuscules). Ils couvrent notamment :

- **le réseau** : aller-retour vecteur ↔ réseau, ordre des poids conforme aux conventions, calcul à la main, vecteur de mauvaise taille ou d'un autre environnement refusé ;
- **les environnements** : chaque mode de récompense (`delayed` conserve le score total, `binary` suit le seuil de réussite), modes inconnus refusés ;
- **le budget** : jamais dépassé, même au milieu d'une évaluation ou d'un rollout PPO ; budget nul refusé ;
- **les méthodes** : le GA et CMA-ES (complet et diagonal) résolvent un problème jouet (fonction sphère) ; reproductibilité à graine égale ; la graine 0 de `cma` (qui signifie « aléatoire ») est bien évitée ; l'élitisme ne fait jamais baisser le meilleur score ;
- **PPO** : l'acteur a le même nombre de poids que notre MLP, et le vecteur converti reproduit exactement ses sorties et ses actions ;
- **le vérificateur** : il rejette un budget dépassé, un vecteur de mauvaise taille ou d'un autre environnement, et un run « triché » dans la grille d'expériences ;
- **les pipelines** : smoke test de toutes les méthodes, grille d'expériences, courbes, démo et GIF.

## Résultats et évaluation

Tous les scores de cette section viennent du vérificateur (100 épisodes de test neufs, récompense dense), sauf mention contraire. On donne toujours la moyenne ± l'écart-type **entre les 5 seeds**, jamais le meilleur run seul. Le détail, les courbes et les figures sont dans `notebooks/resultats.ipynb`.

### Comparaison principale : GA, CMA-ES et PPO

Même réseau (114 poids sur CartPole, 420 sur LunarLander), même budget de pas, 5 seeds. Le vérificateur a contrôlé qu'aucun run ne dépasse le budget.

**Baselines simples** : actions au hasard 22,5 ± 11,4 (CartPole) et −187,4 ± 106,9 (LunarLander) ; règle écrite à la main sur CartPole (« pousser du côté où le bâton tombe ») : 500/500 ; réseau aux poids aléatoires, non entraîné : 67,9 (CartPole) et −328,4 (LunarLander).

| Score de test | CartPole dense | CartPole delayed | CartPole binary | LunarLander dense | LunarLander delayed | LunarLander binary |
|---|---|---|---|---|---|---|
| GA | 500 | 500 | 500 | 218 ± 51 (83 %) | 218 ± 51 (83 %) | −136 ± 223 (17 %) |
| CMA-ES | 500 | 500 | 354 ± 190 | 206 ± 97 (79 %) | 206 ± 97 (79 %) | −460 ± 178 (0 %) |
| PPO | 500 | **9,4** | **15,8** | **254 ± 4 (98 %)** | **84 ± 53 (23 %)** | −568 ± 195 (0 %) |
| Réseau aléatoire | 67,9 | 67,9 | 67,9 | −328 | −328 | −328 |

Entre parenthèses : part des épisodes de test réussis (score ≥ 200), moyennée sur les 5 seeds. `delayed` = toute la récompense au dernier pas (même score total) ; `binary` = 1 au dernier pas si l'épisode est réussi, sinon 0. Le test se fait toujours en récompense dense.

**Ce qu'on en retient :**

- **CartPole est trop facile pour classer les méthodes** en récompense dense : les trois atteignent 500/500, comme la règle à la main. La vitesse les départage : le score d'entraînement atteint 475 après 15 000 à 110 000 pas pour le GA, 14 000 à 90 000 pour CMA-ES, et 98 000 à 152 000 pour PPO.
- **En récompense dense sur LunarLander, PPO est le meilleur** (254 ± 4, 98 % de réussite). L'évolution apprend aussi à atterrir sans aucun gradient (GA 218, CMA-ES 206), mais de façon moins précise et moins régulière.
- **En récompense retardée, le classement s'inverse.** Le GA et CMA-ES ne voient que le score total de l'épisode : leurs poids sont identiques au bit près à ceux du mode dense. PPO s'effondre (9,4 sur CartPole, pire que le hasard ; 84 sur LunarLander), parce qu'il doit attribuer la récompense aux bonnes actions.
- **En récompense binaire, tout le monde souffre** : il faut réussir un épisode entier par chance pour recevoir un signal. Le GA s'en sort le mieux grâce à sa population (500 sur CartPole, 17 % de réussite sur LunarLander).

### PPO en récompense retardée : un problème d'attribution du crédit

**Hypothèse** : en mode `delayed`, toute la récompense arrive au pas où l'épisode se termine. Avec γ = 0,98 et λ = 0,8 (réglages de RL Baselines3 Zoo), PPO crédite surtout les dernières actions, celles qui ont fait tomber le bâton, et les renforce.

**Test** (`experiments/ppo_delayed_credit.py`, CartPole, 200 000 pas, 2 seeds, aperçu sur 20 épisodes de test) :

| Réglage de PPO | Score de test (seeds 0 et 1) |
|---|---|
| Zoo (γ = 0,98, λ = 0,8) | ≈ 9 (grille principale) |
| γ = 0,98, λ = 1 | 42 et 32 |
| γ = 1, λ = 1 (retours de Monte-Carlo) | **171 et 123** |

Avec γ = 1 et λ = 1, chaque action est créditée du score total de l'épisode, comme dans l'évolution, et PPO réapprend. Le problème vient donc bien de l'attribution du crédit dans le temps. Ce test est un aperçu (2 seeds, 20 épisodes) et non une mesure du vérificateur.

### Algorithme génétique : premiers résultats (décembre 2026)

> Ces chiffres ont d'abord été obtenus avant l'écriture du vérificateur officiel (`verifier.py`), avec le même protocole de test (100 épisodes, graines 10 000 à 10 099, récompense dense). La grille principale (section précédente), passée au vérificateur, retrouve exactement le même score pour le GA sur LunarLander : 218,0 ± 51,4.

**Configuration** : GA par défaut (`GAConfig()` : population 50, 10 parents, 1 élite, σ = 0,1, pas de croisement, 5 épisodes par évaluation), réseau MLP tanh, récompense dense, budget fixé en pas d'environnement.

**CartPole-v1** (h = 16, 114 poids, seed 0) : avec 200 000 pas (environ 5 s), le réseau tient **500/500** sur les épisodes de test.

**LunarLander-v3** (h = 32, 420 poids, 5 seeds × 3 000 000 pas, environ 3 à 5 min par run) :

| Seed | Score de test (moyenne ± écart-type, 100 épisodes) | Épisodes réussis (score ≥ 200) | Score d'entraînement final* |
|---|---|---|---|
| 0 | 240,5 ± 70,4 | 93 % | 259,1 |
| 1 | 185,0 ± 153,1 | 74 % | 259,5 |
| 2 | 266,6 ± 31,7 | 98 % | 266,4 |
| 3 | 264,1 ± 50,8 | 96 % | 270,2 |
| 4 | 133,7 ± 143,7 | 54 % | 273,4 |
| **Moyenne** | **218,0 ± 51,4** (entre seeds) | **83 %** | 265,7 |

\* Score du meilleur individu de la dernière génération, sur ses 5 épisodes d'entraînement.

Pour comparaison, un réseau aléatoire non entraîné obtient −328 sur LunarLander (grille principale, vérificateur).

**Interprétation :**

- Le GA **résout LunarLander sans aucun gradient** : 3 seeds sur 5 dépassent 240 en test, avec plus de 90 % d'atterrissages réussis.
- La courbe d'apprentissage dépasse 200 entre 0,3 et 1,3 million de pas selon la seed, puis **plafonne vers 260-270** : la fin du budget sert peu.
- **Le score d'entraînement surestime le score de test**, nettement pour les seeds 1 et 4 (273 en entraînement contre 134 en test pour la seed 4). Hypothèse : chaque individu n'est évalué que sur 5 épisodes, et le GA retient le meilleur de 50. Il sélectionne donc en partie des individus *chanceux* sur ces 5 parties (biais de sélection sur une fitness bruitée). Le grand écart-type en test (± 150) indique un agent qui atterrit bien la plupart du temps, mais s'écrase dans une partie des épisodes.
- **Expérience suivante** : réduire ce bruit à budget total identique (voir ci-dessous).

**Reproduire** (depuis `groupe-nograd/`, pour chaque seed de 0 à 4) :

```bash
python -m nograd.train --method ga --env LunarLander-v3 --budget 3000000 --seed 0 \
    --log outputs/curves/ga_lunar_s0.csv --save outputs/ga_lunar_s0.npy
```

### Réglage du GA : réduire le bruit de la fitness (décembre 2026)

> Résultats provisoires, même protocole de test que ci-dessus (à recalculer par `verifier.py`).

**Question** : le biais de sélection observé ci-dessus vient d'une fitness bruitée (5 épisodes par individu). Le réduire améliore-t-il le score de test, **à budget de pas identique** ?

**Variantes testées** (une seule modification à la fois par rapport à `base`) :

- `ep10`, `ep20` : chaque individu est évalué sur 10 ou 20 épisodes au lieu de 5 ;
- `reeval_KxM` : les K meilleurs de chaque génération rejouent M épisodes **nouveaux**, et l'élite est choisie sur la moyenne de tous leurs épisodes (Such et al., 2017). Les parents restent choisis sur les 5 épisodes.

Ces épisodes supplémentaires comptent dans le budget : mesurer plus précisément coûte des générations.

**LunarLander-v3** (h = 32, 5 seeds × 3 000 000 pas, 100 épisodes de test par run) :

| Configuration | Épisodes par génération | Générations | Score de test (moyenne ± écart-type entre seeds) | Épisodes réussis |
|---|---|---|---|---|
| **`base`** | 250 | 42 à 62 | **218,0 ± 51,4** | **83 %** |
| `reeval_10x20` | 450 | 24 à 41 | 149,0 ± 40,1 | 47 % |
| `reeval_5x10` | 300 | 39 à 84 | 147,1 ± 69,5 | 46 % |
| `ep20` | 1 000 | 18 à 26 | 112,8 ± 23,1 | 39 % |
| `ep10` | 500 | 27 à 55 | 87,5 ± 97,8 | 33 % |

Le nombre de générations varie d'une seed à l'autre, car un épisode court (atterrissage rapide ou crash) consomme peu de pas.

**Interprétation :**

- **Aucune variante ne bat la configuration de base.** À budget fixé, le nombre de générations compte plus que la précision de chaque évaluation. Avec `ep20`, le GA ne fait que 18 à 26 générations, contre environ 50 pour `base`.
- **Le GA tolère bien le bruit** : un individu retenu par chance est vite remplacé par de meilleurs descendants. C'est cohérent avec Such et al. (2017), qui évaluent aussi chaque individu sur très peu d'épisodes.
- **Le biais de sélection est pourtant réel.** Avec la réévaluation, le score d'entraînement de l'élite redevient proche du score de test (seed 3 de `reeval_10x20` : 211 en entraînement, 212 en test ; seed 4 : 198 contre 175). À ce budget, le corriger coûte plus qu'il ne rapporte.
- **Limite** : avec 5 seeds et une grande variance entre seeds (de −35 à 233 pour `ep10`), l'écart entre `base` et les variantes `reeval` est probable mais pas démontré statistiquement. L'écart avec `ep10` et `ep20` est plus net.
- **Décision** : on garde la configuration par défaut (`GAConfig()`) pour la comparaison avec CMA-ES et PPO.

**Reproduire** (depuis `groupe-nograd/`, environ 20 min sur 12 cœurs) :

```bash
python experiments/ga_tuning.py --list    # configurations disponibles
python experiments/ga_tuning.py --configs base reeval_10x20 reeval_5x10 ep10 ep20
```

### GA en récompense éparse (décembre 2026)

> Résultats provisoires, même protocole de test que ci-dessus (à recalculer par `verifier.py`). Le GA est entraîné dans le mode indiqué, mais **testé en récompense dense d'origine** : on mesure si l'agent réussit vraiment la tâche.

**Configuration** : `GAConfig()` par défaut, 5 seeds ; CartPole h = 16 et 500 000 pas, LunarLander h = 32 et 3 000 000 pas.

| Environnement | Récompense pendant l'entraînement | Score de test (moyenne ± écart-type entre seeds) | Épisodes réussis |
|---|---|---|---|
| CartPole-v1 | `dense` | 500,0 ± 0,0 | 100 % |
| CartPole-v1 | `delayed` | 500,0 ± 0,0 (poids identiques à `dense`) | 100 % |
| CartPole-v1 | `binary` | 500,0 ± 0,0 | 100 % |
| LunarLander-v3 | `dense` | 218,0 ± 51,4 | 83 % |
| LunarLander-v3 | `binary` | −136,2 ± 222,5 | 17 % |

Détail de LunarLander en `binary`, seed par seed : −162,6 / 82,0 / −192,7 / −509,5 / 101,7 (de 0 % à 52 % d'épisodes réussis).

**Interprétation :**

- **`delayed` ne change rien pour le GA, et c'est vérifié exactement** : sur les 5 seeds, les poids finaux sont identiques au bit près à ceux de `dense`. Le GA ne voit que le score total de chaque épisode, qui est le même dans les deux modes. Le moment où la récompense arrive lui est indifférent. C'est l'hypothèse à confronter à PPO, qui doit, lui, attribuer la récompense aux bonnes actions.
- **`binary` sur CartPole ne gêne pas le GA** : quelques individus tiennent les 500 pas dès les premières générations (premier succès entre 13 000 et 20 000 pas selon la seed). Le signal « réussi / raté » suffit alors à sélectionner.
- **`binary` sur LunarLander dégrade fortement le GA** : 17 % d'épisodes réussis contre 83 % en `dense`. Tant qu'aucun individu n'atteint 200, toute la population vaut 0, et la sélection se fait au hasard. Il faut attendre un succès par chance (premier succès entre 68 000 et 1 270 000 pas selon la seed). Ensuite, le signal reste très pauvre : une fitness de 0,2 signifie « 1 épisode réussi sur 5 », sans aucune nuance entre un crash et un atterrissage presque réussi. Deux seeds sur cinq apprennent partiellement (82 et 102 en test), les trois autres échouent.
- **Conclusion** : l'évolution est insensible au **moment** de la récompense, mais pas à sa **rareté**. Une récompense qui ne distingue pas les échecs entre eux lui enlève sa pente.

**Reproduire** (depuis `groupe-nograd/`) :

```bash
python experiments/ga_tuning.py --env CartPole-v1 --budget 500000 --reward-mode delayed
python experiments/ga_tuning.py --env CartPole-v1 --budget 500000 --reward-mode binary
python experiments/ga_tuning.py --env LunarLander-v3 --budget 3000000 --reward-mode binary
```

### GA et taille du réseau (décembre 2026)

> Résultats provisoires, même protocole de test que ci-dessus (à recalculer par `verifier.py`).

**Question** : le GA reste-t-il efficace quand le nombre de poids à optimiser augmente ?

**Configuration** : `GAConfig()` par défaut (σ = 0,1 fixe), LunarLander-v3, récompense dense, 5 seeds × 3 000 000 pas ; seule la taille cachée h change.

| h | Poids | Score de test (moyenne ± écart-type entre seeds) | Épisodes réussis | Scores de test par seed | Score d'entraînement ≥ 200 atteint après |
|---|---|---|---|---|---|
| 8 | 108 | 192,0 ± 52,1 | 64 % | 255 / 254 / 136 / 167 / 149 | 0,3 à 1,3 M pas |
| 32 | 420 | **218,0 ± 51,4** | **83 %** | 241 / 185 / 267 / 264 / 134 | 0,3 à 1,3 M pas |
| 128 | 1 668 | 216,0 ± 43,6 | 78 % | 236 / 214 / 138 / 270 / 223 | 0,6 à 1,6 M pas |
| 512 | 6 660 | 171,3 ± 45,1 | 59 % | 209 / 108 / 138 / 171 / 231 | 0,9 à 1,3 M pas |

Le temps par pas d'environnement ne dépend pratiquement pas de h (la simulation physique domine) : à budget égal, chaque taille fait un nombre comparable de générations (34 à 69). Les écarts viennent donc de la difficulté de la recherche, pas de la vitesse de calcul.

**Interprétation :**

- **Le GA passe à l'échelle mieux qu'attendu** : avec 60 fois plus de poids (108 → 6 660), il apprend encore à atterrir sur toutes les seeds (score d'entraînement ≥ 200 partout). C'est cohérent avec Such et al. (2017), qui font évoluer des réseaux de plusieurs millions de poids.
- **h = 32 et h = 128 sont équivalents** : l'écart (218 contre 216) est bien inférieur à la variance entre seeds.
- **h = 512 est en retrait** (171, 59 % de réussite) : le grand réseau atteint 200 en entraînement plus tard, et ses performances se dégradent davantage en test. La tendance est nette, mais 5 seeds ne suffisent pas à la démontrer statistiquement (les scores par seed se recouvrent).
- **h = 8 est aussi en retrait** (192, 64 %) : 8 neurones cachés limitent probablement ce que le réseau peut représenter, plutôt que l'optimisation.

**Expérience complémentaire : adapter σ à la taille du réseau.** Avec σ = 0,1 fixe, une mutation déplace le réseau d'environ σ × √(nombre de poids) : environ 2 pour h = 32, mais 8 pour h = 512. Le recul à h = 512 vient-il de la dimension, ou de mutations trop fortes ? On relance h = 512 avec σ = 0,1 × √(420 / 6 660) ≈ 0,025, qui redonne la même amplitude de mutation qu'à h = 32.

| h | σ | Amplitude d'une mutation | Score de test (moyenne ± écart-type entre seeds) | Épisodes réussis | Scores de test par seed |
|---|---|---|---|---|---|
| 32 | 0,1 | ≈ 2 | 218,0 ± 51,4 | 83 % | 241 / 185 / 267 / 264 / 134 |
| 512 | 0,1 | ≈ 8 | 171,3 ± 45,1 | 59 % | 209 / 108 / 138 / 171 / 231 |
| 512 | **0,025** | ≈ 2 | **212,6 ± 79,3** | **81 %** | 239 / 239 / 265 / 264 / 56 |

- **Avec σ adapté, h = 512 retrouve le niveau de h = 32** (213 contre 218, 81 % contre 83 % de réussite). Quatre seeds sur cinq atteignent 239 à 265 en test, avec 92 à 98 % d'atterrissages réussis.
- **Le recul observé à σ = 0,1 venait donc surtout de mutations trop fortes, pas du nombre de poids.** Le GA passe bien à l'échelle, à condition de régler σ en fonction de la taille du réseau.
- **Limite** : la seed 4 échoue (56 en test). Son score d'entraînement n'atteint 200 qu'après 2,9 millions de pas : des mutations plus petites explorent plus lentement, et un mauvais départ peut ne pas être rattrapé dans le budget. D'où le grand écart-type entre seeds (± 79). Une seule valeur de σ a été testée.

**Reproduire** (depuis `groupe-nograd/`, environ 20 min par taille avec 5 runs en parallèle) :

```bash
python experiments/ga_tuning.py --hidden 8 32 128 512
python experiments/ga_tuning.py --hidden 512 --configs sigma0.025
```


### CMA-ES et taille du réseau (décembre 2026)

> Scores calculés par `verifier.py` (100 épisodes de test, graines 10 000 à 10 099, récompense dense).

**Question** : que devient CMA-ES quand le réseau grossit ? CMA-ES apprend une matrice de covariance C de taille n × n (n = nombre de poids) : sa mémoire et son coût de calcul croissent en O(n²), contrairement au GA.

**Configuration** : `CMAESConfig()` par défaut (σ₀ = 0,5, population par défaut de `cma` : 4 + 3 ln n, 5 épisodes par évaluation), récompense dense, 5 seeds par taille, budgets des CONVENTIONS (500 000 pas pour CartPole, 3 000 000 pour LunarLander) ; seule la taille cachée h change. On compare CMA-ES complet et sa variante à covariance diagonale (sep-CMA, option `--diagonal`), dont le coût est en O(n).

Mesures : score et temps = moyenne des 5 seeds ; mémoire = médiane du pic de mémoire résidente du processus (`ru_maxrss`, un processus neuf par run). Ce pic inclut Python, NumPy et l'environnement (environ 86 Mo sur CartPole, 340 Mo sur LunarLander). Tous les runs viennent de la même machine (Linux sous WSL, Python 3.14, 12 cœurs logiques, 7,6 Go de mémoire).

**CartPole-v1** (500 000 pas, 8 runs en parallèle) :

| h | Poids | Score de test (complet / diagonal) | Mémoire (complet / diagonal) | Temps par run (complet / diagonal) |
|---|---|---|---|---|
| 8 | 58 | 500,0 / 500,0 | 88 / 86 Mo | 35 / 25 s |
| 32 | 226 | 499,2 / 500,0 | 92 / 86 Mo | 34 / 31 s |
| 128 | 898 | 500,0 / 499,5 | 141 / 88 Mo | 40 / 33 s |
| 512 | 3 586 | 500,0 / 500,0 | 396 / 94 Mo | 75 / 46 s |

**LunarLander-v3** (3 000 000 pas) :

| h | Poids | Score de test, complet (moyenne ± écart-type entre seeds) | Score de test, diagonal | Mémoire (complet / diagonal) | Temps par run (complet / diagonal) |
|---|---|---|---|---|---|
| 8 | 108 | 178,0 ± 100,1 | 209,8 ± 61,4 | 342 / 340 Mo | 335 / 338 s |
| 32 | 420 | 209,4 ± 89,7 | 196,5 ± 86,8 | 382 / 330 Mo | 374 / 382 s |
| 128 | 1 668 | 156,5 ± 116,5 | 144,8 ± 81,2 | 569 / 365 Mo | 410 / 383 s |
| 512 | 6 660 | **225,7 ± 42,0** | 220,3 ± 85,5 | **2 814** / 390 Mo | 614* / 448 s |

\* Les runs h = 512 complets (2,8 Go chacun) ont été lancés un par un ; tous les autres runs LunarLander, 4 en parallèle. Les temps ne se comparent donc qu'entre runs lancés de la même façon.

Scores de test par seed (0 à 4) :

| h | Complet | Diagonal |
|---|---|---|
| 8 | 176 / 241 / 230 / 258 / −15 | 250 / 239 / 90 / 255 / 214 |
| 32 | 273 / 275 / 55 / 161 / 284 | 34 / 271 / 210 / 197 / 270 |
| 128 | 233 / 181 / 168 / −66 / 266 | 268 / 102 / 210 / 95 / 49 |
| 512 | 170 / 266 / 260 / 254 / 179 | 265 / 254 / 263 / 50 / 269 |

**Interprétation :**

- **À ces tailles, CMA-ES ne décroche pas en score : il décroche en coût.** À h = 512, CMA-ES complet obtient 225,7 en moyenne et résout LunarLander (seuil de 200). Le score ne suit aucune tendance nette avec h : les écarts entre tailles sont plus petits que la variance entre seeds.
- **La mémoire de CMA-ES complet explose avec n.** Sur LunarLander, elle passe de 342 Mo (h = 8) à 2,8 Go (h = 512), alors que la variante diagonale reste entre 330 et 390 Mo pour toutes les tailles. À h = 512, une seule matrice n × n en float64 occupe déjà 6 660² × 8 octets ≈ 355 Mo, et la bibliothèque en garde plusieurs (covariance, vecteurs propres, copies de travail).
- **Conséquence pratique observée** : sur une machine de 7,6 Go, lancer 4 runs h = 512 complets en parallèle a fait tomber le sous-système Linux (WSL) par manque de mémoire ; il a fallu les lancer un par un. Avec un réseau 10 fois plus grand (h = 5 120, environ 66 000 poids), une seule matrice n × n pèserait environ 35 Go : CMA-ES complet deviendrait inutilisable sur un PC, alors que le GA, dont la mémoire croît en O(n), resterait possible.
- **La variante diagonale obtient des scores du même ordre** (220,3 à h = 512) avec 7 fois moins de mémoire, au prix de ne plus apprendre les corrélations entre poids. Sur cette tâche, ces corrélations ne semblent pas indispensables.
- **Comparaison avec le GA** (sections précédentes, même budget de 3 000 000 pas, chiffres du GA encore provisoires) : GA 192 / 218 / 216 / 171 (213 avec σ adapté) pour h = 8 / 32 / 128 / 512, contre 178 / 209 / 157 / 226 pour CMA-ES complet. Les deux méthodes sont du même ordre. CMA-ES adapte σ tout seul, là où le GA a dû être réglé à la main pour h = 512, mais il coûte beaucoup plus de mémoire.
- **Grande variance entre seeds** : chaque taille compte au moins une seed en échec (−66 à h = 128, −15 à h = 8). Avec 5 seeds, on ne peut pas classer les tailles entre elles sur le score.

**Contrôle de reproductibilité.** Une partie des mêmes runs (LunarLander, complet, seeds 2 à 4) a été relancée sur une autre machine, sous Windows. Les scores diffèrent : par exemple 54,5 sous Linux contre 249,6 sous Windows pour h = 32, seed 2, mais 259,7 contre 259,1 pour h = 512, seed 2. Sur une même machine, un run se reproduit au bit près ; entre systèmes, de petites différences de calcul flottant (NumPy, Box2D) s'amplifient sur des millions de pas. C'est aussi ce qui explique l'écart avec la grille principale pour h = 32 (206,3 dans le notebook, 209,4 ici) : les deux séries n'ont pas tourné sur la même machine. Cela confirme que la variance entre seeds est grande et qu'il faut comparer des moyennes sur plusieurs seeds, jamais un run isolé.

**Reproduire** (depuis `groupe-nograd/` ; la mesure mémoire demande Linux ou macOS) :

```bash
python experiments/cmaes_scaling.py --env CartPole-v1 --workers 8
python experiments/cmaes_scaling.py --env CartPole-v1 --diagonal --workers 8
python experiments/cmaes_scaling.py --env LunarLander-v3 --hidden 512 --workers 1   # environ 2,8 Go par run
python experiments/cmaes_scaling.py --env LunarLander-v3 --hidden 128 32 8 --workers 4
python experiments/cmaes_scaling.py --env LunarLander-v3 --diagonal --workers 4
```

## Limites et plan B

**Limites des résultats :**

- **5 seeds par configuration** : les grandes tendances sont nettes, mais les petits écarts (par exemple entre tailles de réseau, ou entre GA et CMA-ES) ne sont pas démontrés statistiquement.
- **Reproductibilité limitée à une même machine** : un run se reproduit au bit près sur la même machine, mais pas entre Linux et Windows (voir l'étude de passage à l'échelle).
- **PPO n'a pas été réglé par nous** : il utilise les hyperparamètres de RL Baselines3 Zoo, seule l'architecture est imposée. Il entraîne en plus un critique que l'évolution n'a pas. Le test γ = λ = 1 montre que d'autres réglages changeraient ses résultats en récompense retardée.
- **Les courbes d'entraînement ne mesurent pas la même chose** selon la méthode (meilleur individu de la génération pour le GA et CMA-ES, moyenne de la politique stochastique pour PPO) : seuls les scores du vérificateur servent à comparer les niveaux.
- **Une partie des résultats du GA reste provisoire** (réglage, récompense éparse, taille du réseau) : obtenue avec le même protocole de test, mais avant l'écriture du vérificateur.
- **Réseaux petits** (au plus 6 660 poids) : on ne teste pas les réseaux de millions de poids de Such et al. (2017) ou Salimans et al. (2017). La conclusion sur CMA-ES (coût en O(n²)) s'appuie sur la mesure de mémoire et sur son extrapolation.
- **Le bonus `openai_es.py`** (ES de Salimans et al.) prévu dans la fiche projet n'a pas été réalisé.

**Coût** : tout tourne sur CPU. Un run CartPole prend de quelques secondes à une minute ; un run LunarLander de 3 à 12 minutes selon la méthode et la taille du réseau. La grille complète demande plusieurs heures sur un PC portable, d'où la reprise automatique des runs déjà faits. CMA-ES complet à h = 512 demande environ 2,8 Go de mémoire par run.

**Dépendances externes** : uniquement des bibliothèques Python installées par `requirements.txt` ; aucun service en ligne, aucune clé d'API, aucune donnée téléchargée. Box2D (LunarLander) peut être difficile à installer sous Windows ; en secours, CartPole suffit à faire tourner tout le pipeline.

**Plan B de la démo** : si la fenêtre graphique ou l'installation pose problème en soutenance, on montre un GIF enregistré à l'avance avec `python -m nograd.record` (épisode joué sur une graine de test), ou les scores seuls avec `python -m nograd.demo --no-render`.

## Répartition du travail

Chaque membre est responsable d'un bloc ; toutes ont relu le code des autres et doivent pouvoir expliquer l'ensemble en soutenance.

| Membre | Code | Expériences et analyse |
|---|---|---|
| @dev-Clarisse | `policy.py`, `envs.py` (modes de récompense), `evaluate.py` (fitness et budget), `training.py`, `ga.py`, `train.py`, `demo.py` et leurs tests | Réglage du GA (bruit de la fitness), GA en récompense éparse, GA et taille du réseau ; règles communes (`CONVENTIONS.md`), mise en place du dépôt, coordination Git |
| @leticiagaspar | `cmaes.py`, `verifier.py`, `experiments/cmaes_scaling.py` et leurs tests | Passage à l'échelle de CMA-ES (complet vs diagonal, CartPole et LunarLander), contrôle de reproductibilité entre machines |
| @bbgeo1020 | `ppo_baseline.py` (conversion des poids), `baselines.py`, `run_experiments.py`, `plots.py`, `record.py`, `experiments/ppo_delayed_credit.py` et leurs tests | Grille principale (3 méthodes × 2 environnements × 3 modes × 5 seeds), récompense éparse, attribution du crédit chez PPO, notebook final |

**Mode de collaboration** : les règles communes (interface `train()`, format des poids, budget, graines, formats CSV) ont été fixées dès le début dans `CONVENTIONS.md`. Chacune travaille sur sa propre branche (`cla/…`, `let/…`, `geo/…`) et ouvre une Pull Request vers `main` du fork, relue par une autre membre avant fusion. Les commits sont petits et préfixés (`feat:`, `fix:`, `test:`, `exp:`, `docs:`).

**Usage d'assistants IA** : une partie du code, des tests et de la documentation a été écrite avec l'aide de Claude (Anthropic). Tout ce qui a été commité a été relu, exécuté et testé par le groupe.

## Licence et références

**Code du groupe** : sous la licence MIT du dépôt du cours (fichier `LICENSE` à la racine).

**Données** : aucune donnée externe ; uniquement des environnements simulés gymnasium (voir `data/README.md`).

**Bibliothèques utilisées** (versions dans `requirements.txt`) :

| Bibliothèque | Usage | Licence |
|---|---|---|
| Gymnasium (avec Box2D) | environnements CartPole-v1 et LunarLander-v3 | MIT (Box2D : zlib) |
| NumPy | réseau, GA, calculs | BSD-3-Clause |
| cma (pycma) | CMA-ES | BSD-3-Clause |
| Stable-Baselines3 | PPO | MIT |
| PyTorch | réseau de PPO | BSD-3-Clause |
| Matplotlib | figures | licence Matplotlib (type PSF) |
| Pillow | GIF de la démo | MIT-CMU (HPND) |
| pytest | tests | MIT |

Les hyperparamètres de PPO viennent de RL Baselines3 Zoo (MIT).

**Références** :

- T. Salimans, J. Ho, X. Chen, S. Sidor, I. Sutskever, *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*, 2017, arXiv:1703.03864.
- F. P. Such, V. Madhavan, E. Conti, J. Lehman, K. O. Stanley, J. Clune, *Deep Neuroevolution: Genetic Algorithms Are a Competitive Alternative for Training Deep Neural Networks for Reinforcement Learning*, 2017, arXiv:1712.06567.
- N. Hansen, *The CMA Evolution Strategy: A Tutorial*, 2016, arXiv:1604.00772.
- R. Ros, N. Hansen, *A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity* (sep-CMA-ES), PPSN 2008.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, *Proximal Policy Optimization Algorithms*, 2017, arXiv:1707.06347.
- A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 22(268), 2021.
- Notebooks du cours CoursIA : Search-05-GeneticAlgorithms et RL-01-Premiers-Pas-Stable-Baselines3.
