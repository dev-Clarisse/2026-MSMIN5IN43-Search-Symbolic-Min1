# Nom du projet

## Groupe

| Membre | Contribution principale |
|---|---|
| À compléter | À compléter |

## Sujet

- **Identifiant du catalogue :** à compléter
- **Problématique :** à compléter
- **MVP :** à compléter

## Architecture

Décrivez les composants, les flux de données, les modèles et services externes. Ajoutez un schéma si utile.

## Installation

Prérequis : Python 3.11 à 3.13. Depuis le dossier `groupe-nograd/` :

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows (PowerShell)
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt  # dépendances aux versions figées
pip install -e .                 # installe le paquet `nograd` en mode éditable
```

`pip install -e .` rend le paquet `nograd` (dossier `src/nograd/`) importable depuis n'importe quel script ou notebook, sans régler `PYTHONPATH`. Les modifications du code sont prises en compte sans réinstaller.

Vérification rapide : `python -c "import nograd, gymnasium as gym; gym.make('LunarLander-v3'); print('OK')"`

Le projet n'utilise aucune clé d'API : `.env.example` ne contient aucune variable obligatoire. Ne commitez jamais de `.env`.

## Utilisation

Entraîner un réseau et sauvegarder ses poids :

```bash
python -m nograd.train --method ga --env CartPole-v1 --budget 200000 --save outputs/ga_cartpole.npy
python -m nograd.train --method ga --env LunarLander-v3 --budget 3000000 --log outputs/curves/ga_lunar.csv
```

Faire jouer un réseau (fenêtre graphique) :

```bash
python -m nograd.demo --params outputs/ga_cartpole.npy   # poids entraînés
python -m nograd.demo                                  # CartPole, réseaux aléatoires, avec fenêtre
python -m nograd.demo --env LunarLander-v3 --episodes 3
python -m nograd.demo --no-render                      # scores seuls, sans fenêtre
python -m nograd.demo --params chemin/vers/poids.npy   # faire jouer des poids entraînés
```

## Tests

```bash
python -m pytest -v
```

Indiquez les résultats obtenus et les cas d'échec couverts.

## Résultats et évaluation

Présentez la baseline, le protocole, les métriques, les résultats et leur interprétation. Ne sélectionnez pas uniquement les exemples favorables.

### Résultats préliminaires : algorithme génétique (décembre 2026)

> Résultats provisoires, obtenus avant l'écriture du vérificateur officiel (`verifier.py`). Le protocole de test est le même que celui prévu pour le vérificateur (100 épisodes, graines 10 000 à 10 099, récompense dense), mais les chiffres seront recalculés par celui-ci.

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

Pour comparaison, un réseau aléatoire obtient environ −500 sur LunarLander.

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

## Limites et plan B

Documentez les limites connues, le coût, les dépendances externes et le mode de démonstration de secours.

## Répartition du travail

Expliquez la contribution de chaque membre et le mode de collaboration.

## Licence et références

Listez les licences du code, des modèles et des données, puis les ressources utilisées.
