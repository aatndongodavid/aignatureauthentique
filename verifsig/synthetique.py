"""Fausses signatures dessinées par programme, POUR TESTER LE CODE uniquement.

Les résultats obtenus sur ces images n'ont aucune valeur scientifique : seuls
ceux mesurés sur CEDAR doivent figurer dans le rapport.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from .donnees import ecrire_image


def _modele(rng) -> list:
    """Points de contrôle propres à un « signataire » : un à trois traits."""
    traits = []
    for _ in range(int(rng.integers(1, 4))):
        n = int(rng.integers(6, 11))
        x = np.sort(rng.uniform(40, 460, n))
        x += rng.normal(0, 25, n)
        y = rng.uniform(60, 190, n)
        traits.append(np.stack([x, y], axis=1))
    return traits


def _dessiner(traits, rng, deformation: float, tremblement: float) -> np.ndarray:
    fond = int(rng.integers(225, 250))
    image = np.full((250, 500), fond, dtype=np.uint8)
    angle = np.deg2rad(rng.normal(0, 1.5))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    echelle = rng.normal(1, 0.04, 2)
    epaisseur = int(rng.integers(2, 5))
    for points in traits:
        bruites = points + rng.normal(0, deformation, points.shape)
        bruites = (bruites - [250, 125]) @ rotation.T * echelle + [250, 125]
        t = np.linspace(0, 1, len(bruites))
        courbe = CubicSpline(t, bruites)(np.linspace(0, 1, 250))
        courbe += rng.normal(0, tremblement, courbe.shape)
        courbe = np.clip(courbe, [3, 3], [496, 246]).astype(np.int32)
        cv2.polylines(image, [courbe], False, int(rng.integers(20, 90)), epaisseur, cv2.LINE_AA)
    bruit = rng.normal(0, 3, image.shape)
    return np.clip(image + bruit, 0, 255).astype(np.uint8)


def generer(dossier, n_signataires: int = 10, n_par_classe: int = 12, graine: int = 0) -> Path:
    """Crée un petit jeu avec la même convention de noms que CEDAR."""
    dossier = Path(dossier)
    rng = np.random.default_rng(graine)
    for s in range(1, n_signataires + 1):
        modele = _modele(rng)
        for i in range(1, n_par_classe + 1):
            ecrire_image(dossier / "full_org" / f"original_{s}_{i}.png",
                         _dessiner(modele, rng, deformation=4, tremblement=0.15))
            ecrire_image(dossier / "full_forg" / f"forgeries_{s}_{i}.png",
                         _dessiner(modele, rng, deformation=11, tremblement=0.8))
    return dossier
