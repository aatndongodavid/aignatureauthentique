"""Extraction des caractéristiques, rangées par famille.

Chaque signature est décrite par cinq vecteurs :
    geometrie  forme globale (proportions, densité, centre de gravité, moments...)
    profils    projections horizontale et verticale de l'encre
    squelette  longueur du tracé, extrémités, intersections
    hog        orientations locales des contours
    lbp        micro-texture autour du tracé
"""

import hashlib
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.feature import hog, local_binary_pattern
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from .config import DOSSIER_CACHE, Config
from .donnees import lire_image
from .pretraitement import pretraiter

GROUPES = ("geometrie", "profils", "squelette", "hog", "lbp")

# À augmenter dès que le calcul d'une caractéristique ou le prétraitement change,
# pour invalider le cache.
VERSION = 1


def geometrie(recadree: np.ndarray) -> np.ndarray:
    h, w = recadree.shape
    n = recadree.sum()
    ys, xs = np.nonzero(recadree)
    region = regionprops(recadree.astype(np.uint8))[0]
    hu = cv2.HuMoments(cv2.moments(recadree.astype(np.uint8), binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)  # échelle logarithmique
    composantes = label(recadree, connectivity=2).max()
    return np.array([
        np.log(w / h),                       # allongement
        n / (h * w),                         # densité d'encre
        xs.mean() / w,                       # centre de gravité
        ys.mean() / h,
        xs.std() / w,                        # dispersion
        ys.std() / h,
        region.solidity,                     # encre / enveloppe convexe
        region.eccentricity,
        np.sin(2 * region.orientation),      # inclinaison générale
        np.cos(2 * region.orientation),
        np.log1p(composantes),               # nombre de morceaux (levers de stylo)
        *hu[:4],
    ], dtype=np.float32)


def profils(normalisee: np.ndarray, n_bandes: int = 20) -> np.ndarray:
    resultat = []
    for axe in (0, 1):
        projection = normalisee.sum(axis=axe).astype(float)
        bandes = np.array([b.mean() for b in np.array_split(projection, n_bandes)])
        resultat.append(bandes / (bandes.sum() + 1e-9))
    return np.concatenate(resultat).astype(np.float32)


def squelette(recadree: np.ndarray) -> np.ndarray:
    sq = skeletonize(np.pad(recadree, 1))
    longueur = sq.sum()
    voisins = ndi.convolve(sq.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    voisins = voisins - sq
    extremites = np.sum(sq & (voisins == 1))
    intersections = label(sq & (voisins >= 3), connectivity=2).max()
    diagonale = np.hypot(*recadree.shape)
    echelle = max(longueur, 1)
    return np.array([
        longueur / diagonale,                 # longueur relative du tracé
        recadree.sum() / echelle / diagonale * 100,  # épaisseur relative du trait
        100 * extremites / echelle,
        100 * intersections / echelle,
    ], dtype=np.float32)


def histogrammes_gradients(normalisee: np.ndarray) -> np.ndarray:
    lissee = cv2.GaussianBlur(normalisee.astype(np.float32), (0, 0), 1.0)
    return hog(
        lissee, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
        block_norm="L2-Hys", feature_vector=True,
    ).astype(np.float32)


def motifs_binaires_locaux(normalisee: np.ndarray, grille=(2, 4)) -> np.ndarray:
    lissee = cv2.GaussianBlur(normalisee.astype(np.float32), (0, 0), 1.0)
    codes = local_binary_pattern((lissee * 255).astype(np.uint8), P=8, R=1, method="uniform")
    # Seuls les pixels proches du tracé comptent, sinon le fond domine l'histogramme.
    zone = ndi.binary_dilation(normalisee, iterations=2)
    histogrammes = []
    for bande_codes, bande_zone in zip(np.array_split(codes, grille[0]), np.array_split(zone, grille[0])):
        for c, z in zip(np.array_split(bande_codes, grille[1], axis=1),
                        np.array_split(bande_zone, grille[1], axis=1)):
            h = np.bincount(c[z].astype(int), minlength=10).astype(float)
            histogrammes.append(h / (h.sum() + 1e-9))
    return np.concatenate(histogrammes).astype(np.float32)


def decrire(image: np.ndarray, config: Config = Config()) -> dict:
    """Prétraite une image et renvoie sa représentation complète."""
    sig = pretraiter(image, config)
    return {
        "geometrie": geometrie(sig.recadree),
        "profils": profils(sig.normalisee),
        "squelette": squelette(sig.recadree),
        "hog": histogrammes_gradients(sig.normalisee),
        "lbp": motifs_binaires_locaux(sig.normalisee),
        "image": sig.normalisee,  # utilisée par le réseau siamois
    }


def _decrire_fichier(chemin, config):
    try:
        return decrire(lire_image(chemin), config)
    except ValueError as erreur:
        raise ValueError(f"{chemin} : {erreur}") from erreur


def extraire(echantillons, config: Config = Config(), cache: bool = True, n_jobs: int = -1) -> list:
    """Décrit toutes les signatures, avec mise en cache sur disque."""
    empreinte = hashlib.sha1()
    empreinte.update(f"{VERSION}|{config.hauteur}|{config.largeur}|{config.marge}|"
                     f"{config.taille_filtre_median}|{config.aire_min_composante}".encode())
    for e in echantillons:
        etat = Path(e.chemin).stat()
        empreinte.update(f"{e.chemin}|{etat.st_size}|{etat.st_mtime_ns}".encode())
    fichier = DOSSIER_CACHE / f"caracteristiques_{empreinte.hexdigest()[:16]}.joblib"

    if cache and fichier.exists():
        return joblib.load(fichier)

    representations = Parallel(n_jobs=n_jobs)(
        delayed(_decrire_fichier)(e.chemin, config) for e in echantillons
    )
    if cache:
        fichier.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(representations, fichier, compress=3)
    return representations
