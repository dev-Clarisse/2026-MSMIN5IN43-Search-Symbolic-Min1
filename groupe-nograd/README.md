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
- **Prochaine expérience** : réduire ce bruit, soit en évaluant chaque individu sur plus d'épisodes (10, 20), soit en réévaluant les meilleurs candidats sur des épisodes supplémentaires avant de choisir l'élite (comme Such et al., 2017), à budget total identique.

**Reproduire** (depuis `groupe-nograd/`, pour chaque seed de 0 à 4) :

```bash
python -m nograd.train --method ga --env LunarLander-v3 --budget 3000000 --seed 0 \
    --log outputs/curves/ga_lunar_s0.csv --save outputs/ga_lunar_s0.npy
```

## Limites et plan B

Documentez les limites connues, le coût, les dépendances externes et le mode de démonstration de secours.

## Répartition du travail

Expliquez la contribution de chaque membre et le mode de collaboration.

## Licence et références

Listez les licences du code, des modèles et des données, puis les ressources utilisées.
