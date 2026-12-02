"""Prétraitement : du scan en niveaux de gris à une signature binaire normalisée.

Étapes : filtre médian -> seuillage d'Otsu -> suppression des petites taches
-> recadrage sur l'encre -> redimensionnement sans déformation et centrage.

La binarisation supprime le fond du scan. C'est volontaire : si le fond différait
entre authentiques et imitations, un modèle pourrait l'exploiter pour « tricher ».
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config


@dataclass
class SignaturePretraitee:
    recadree: np.ndarray    # booléen, encre = True, proportions d'origine
    normalisee: np.ndarray  # booléen, taille fixe (hauteur, largeur)


def debruiter(image: np.ndarray, taille: int) -> np.ndarray:
    return cv2.medianBlur(image, taille) if taille > 1 else image


def binariser(image: np.ndarray) -> np.ndarray:
    """Seuillage d'Otsu. L'encre (sombre) devient True."""
    if image.min() == image.max():
        return np.zeros(image.shape, dtype=bool)
    _, masque = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return masque > 0


def supprimer_taches(masque: np.ndarray, aire_min: int) -> np.ndarray:
    """Retire les composantes connexes de moins de `aire_min` pixels."""
    _, etiquettes, stats, _ = cv2.connectedComponentsWithStats(
        masque.astype(np.uint8), connectivity=8
    )
    garder = stats[:, cv2.CC_STAT_AREA] >= aire_min
    garder[0] = False  # le fond
    return garder[etiquettes]


def recadrer(masque: np.ndarray) -> np.ndarray:
    """Découpe la plus petite boîte contenant toute l'encre."""
    lignes = np.flatnonzero(masque.any(axis=1))
    colonnes = np.flatnonzero(masque.any(axis=0))
    if lignes.size == 0:
        raise ValueError("Aucune encre détectée dans l'image.")
    return masque[lignes[0]:lignes[-1] + 1, colonnes[0]:colonnes[-1] + 1]


def normaliser(recadree: np.ndarray, hauteur: int, largeur: int, marge: int) -> np.ndarray:
    """Place la signature au centre d'une image de taille fixe, sans la déformer."""
    h, w = recadree.shape
    echelle = min((hauteur - 2 * marge) / h, (largeur - 2 * marge) / w)
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    reduite = cv2.resize(recadree.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA)
    toile = np.zeros((hauteur, largeur), dtype=bool)
    y, x = (hauteur - nh) // 2, (largeur - nw) // 2
    # Seuil bas pour ne pas effacer les traits fins lors de la réduction.
    toile[y:y + nh, x:x + nw] = reduite > 63
    return toile


def pretraiter(image: np.ndarray, config: Config = Config()) -> SignaturePretraitee:
    lisse = debruiter(image, config.taille_filtre_median)
    masque = supprimer_taches(binariser(lisse), config.aire_min_composante)
    recadree = recadrer(masque)
    normalisee = normaliser(recadree, config.hauteur, config.largeur, config.marge)
    return SignaturePretraitee(recadree, normalisee)
