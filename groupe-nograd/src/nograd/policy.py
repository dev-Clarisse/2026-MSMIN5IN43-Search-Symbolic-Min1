"""Le réseau de neurones commun aux trois méthodes (voir CONVENTIONS.md, section 3).

MLP à une couche cachée, activation tanh, avec biais. L'action est l'argmax
des sorties : la politique est déterministe.

Les poids circulent toujours sous forme d'UN vecteur NumPy plat (float64) :

    [ W1 (n_in x n_hidden), b1 (n_hidden), W2 (n_hidden x n_out), b2 (n_out) ]

matrices aplaties ligne par ligne (ordre C). C'est ce format que manipulent
le GA, CMA-ES et le vérificateur, et dans lequel on convertit l'acteur PPO.
"""

from __future__ import annotations

import numpy as np


def n_params(n_in: int, n_hidden: int, n_out: int) -> int:
    """Nombre de paramètres du MLP : (n_in + 1) * n_hidden + (n_hidden + 1) * n_out."""
    for name, value in (("n_in", n_in), ("n_hidden", n_hidden), ("n_out", n_out)):
        if value < 1:
            raise ValueError(f"{name} doit être >= 1, reçu {value}")
    return (n_in + 1) * n_hidden + (n_hidden + 1) * n_out


def hidden_from_n_params(n_total: int, n_in: int, n_out: int) -> int:
    """Retrouve la taille cachée à partir du nombre total de paramètres.

    n_total = (n_in + 1) * h + (h + 1) * n_out  =>  h = (n_total - n_out) / (n_in + 1 + n_out).
    Lève ValueError si aucun entier h ne convient (vecteur d'un autre environnement).
    """
    h, reste = divmod(n_total - n_out, n_in + 1 + n_out)
    if reste != 0 or h < 1:
        raise ValueError(
            f"{n_total} paramètres ne correspondent à aucun réseau {n_in}-h-{n_out} "
            "(vecteur entraîné sur un autre environnement ?)"
        )
    return h


def unflatten(
    params: np.ndarray, n_in: int, n_hidden: int, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Découpe le vecteur plat en (W1, b1, W2, b2).

    Lève ValueError si le vecteur n'a pas la bonne taille : une erreur de
    taille silencieuse fausserait toute la comparaison.
    """
    params = np.asarray(params, dtype=np.float64)
    expected = n_params(n_in, n_hidden, n_out)
    if params.ndim != 1 or params.size != expected:
        raise ValueError(
            f"vecteur de poids de forme {params.shape}, attendu ({expected},) "
            f"pour un réseau {n_in}-{n_hidden}-{n_out}"
        )
    i = 0
    W1 = params[i : i + n_in * n_hidden].reshape(n_in, n_hidden)
    i += n_in * n_hidden
    b1 = params[i : i + n_hidden]
    i += n_hidden
    W2 = params[i : i + n_hidden * n_out].reshape(n_hidden, n_out)
    i += n_hidden * n_out
    b2 = params[i : i + n_out]
    return W1, b1, W2, b2


def flatten(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Opération inverse de `unflatten` : (W1, b1, W2, b2) -> vecteur plat."""
    return np.concatenate([np.ravel(W1), np.ravel(b1), np.ravel(W2), np.ravel(b2)]).astype(
        np.float64
    )


def init_params(
    n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator
) -> np.ndarray:
    """Vecteur de poids initial aléatoire.

    Poids ~ N(0, 1/fan_in) par couche (fan_in = nombre d'entrées de la couche),
    biais à zéro. Cette échelle évite que tanh sature dès le départ, même quand
    la couche cachée grossit (étude de passage à l'échelle).
    """
    W1 = rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_in, n_hidden))
    W2 = rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, n_out))
    return flatten(W1, np.zeros(n_hidden), W2, np.zeros(n_out))


class MLPPolicy:
    """Politique déterministe construite à partir d'un vecteur de poids plat.

    Exemple :
        policy = MLPPolicy(params, n_in=4, n_hidden=16, n_out=2)
        action = policy.act(observation)
    """

    def __init__(self, params: np.ndarray, n_in: int, n_hidden: int, n_out: int) -> None:
        self.n_in, self.n_hidden, self.n_out = n_in, n_hidden, n_out
        # Copie : si l'algorithme modifie son vecteur ensuite, la politique ne change pas.
        self.W1, self.b1, self.W2, self.b2 = (
            a.copy() for a in unflatten(params, n_in, n_hidden, n_out)
        )

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Sorties brutes du réseau (une par action). Accepte une observation ou un lot."""
        obs = np.asarray(obs, dtype=np.float64)
        hidden = np.tanh(obs @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2

    def act(self, obs: np.ndarray) -> int:
        """Action choisie pour une observation : indice de la plus grande sortie."""
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != (self.n_in,):
            raise ValueError(f"observation de forme {obs.shape}, attendu ({self.n_in},)")
        return int(np.argmax(self.forward(obs)))
