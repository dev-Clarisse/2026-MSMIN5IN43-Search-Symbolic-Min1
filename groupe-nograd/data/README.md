# Données

Ce projet n'utilise **aucun jeu de données externe** : rien n'est téléchargé et rien n'est stocké dans ce dossier.

## Provenance

Toutes les données sont **générées par simulation** pendant l'exécution, avec les environnements de la bibliothèque [Gymnasium](https://gymnasium.farama.org/) :

| Environnement | Rôle dans le projet | Observation | Actions |
|---|---|---|---|
| `CartPole-v1` | tâche facile, validation du pipeline | 4 valeurs (position, vitesse, angle, vitesse angulaire) | 2 (gauche, droite) |
| `LunarLander-v3` | tâche principale | 8 valeurs (position, vitesse, angle, contact des pieds…) | 4 (rien, moteur gauche, principal, droit) |

Les épisodes sont reproductibles grâce aux graines (voir `CONVENTIONS.md`) : graines 0 à 4 pour l'entraînement, graines 10 000 à 10 099 pour le test du vérificateur, jamais utilisées à l'entraînement.

## Licence

- Gymnasium : licence MIT.
- Box2D (moteur physique de LunarLander) : licence zlib.

## Récupération

Aucun script de téléchargement n'est nécessaire : `pip install -r requirements.txt` installe Gymnasium et Box2D, qui génèrent les épisodes.

## Résultats produits

Les résultats des expériences (courbes, poids, scores) sont écrits dans `outputs/`, qui n'est **pas versionné** (voir `.gitignore`). Les commandes pour les régénérer sont dans le `README.md` du groupe.
