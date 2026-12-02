"""Chemins et paramètres du projet, regroupés au même endroit."""

from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_CEDAR = RACINE / "data" / "raw" / "CEDAR"
DOSSIER_SYNTHETIQUE = RACINE / "data" / "synthetique"
DOSSIER_CACHE = RACINE / "data" / "processed"
DOSSIER_SORTIES = RACINE / "outputs"


@dataclass(frozen=True)
class Config:
    # Prétraitement
    hauteur: int = 150          # taille de l'image normalisée
    largeur: int = 220
    marge: int = 5              # marge blanche autour de la signature
    taille_filtre_median: int = 3
    aire_min_composante: int = 20  # en dessous (pixels), la tache est du bruit

    # Protocole d'évaluation
    n_references: int = 5       # signatures authentiques connues par personne
    n_plis: int = 5             # validation croisée par signataire
    n_plis_internes: int = 4    # pour choisir le seuil sur l'entraînement
    n_tirages: int = 3          # tirages différents des références
    n_aleatoires_entrainement: int = 12  # signatures d'autres personnes, par tirage
    graine: int = 42
