"""Test de l'enregistrement GIF (vidéo de secours de la démo)."""

from PIL import Image

from nograd.baselines import cartpole_rule_params
from nograd.record import record_gif


def test_gif_d_un_episode(tmp_path):
    path = tmp_path / "demo.gif"
    # Règle à la main : tient 500 pas ; on limite le nombre d'images pour aller vite.
    score = record_gif(cartpole_rule_params(16), "CartPole-v1", path, every=10, max_frames=20)
    assert score == 500.0
    with Image.open(path) as gif:
        assert gif.n_frames >= 2
