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

```bash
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

## Limites et plan B

Documentez les limites connues, le coût, les dépendances externes et le mode de démonstration de secours.

## Répartition du travail

Expliquez la contribution de chaque membre et le mode de collaboration.

## Licence et références

Listez les licences du code, des modèles et des données, puis les ressources utilisées.
