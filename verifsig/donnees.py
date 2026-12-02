"""Lecture du jeu CEDAR.

Les fichiers sont reconnus par leur nom, quelle que soit l'arborescence :
    original_<signataire>_<numéro>.png    signature authentique
    forgeries_<signataire>_<numéro>.png   imitation
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MOTIF = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.(png|jpe?g|tiff?|bmp)$", re.IGNORECASE)

SIGNATAIRES_CEDAR = 55
PAR_CLASSE_CEDAR = 24


@dataclass(frozen=True)
class Echantillon:
    chemin: Path
    signataire: int
    numero: int
    authentique: bool


def indexer(dossier) -> list[Echantillon]:
    """Liste toutes les signatures trouvées sous `dossier`, triées et sans doublon."""
    dossier = Path(dossier)
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier de données introuvable : {dossier}")

    trouves: dict[tuple, Echantillon] = {}
    for chemin in sorted(dossier.rglob("*")):
        m = MOTIF.match(chemin.name)
        if not m or not chemin.is_file():
            continue
        authentique = m.group(1).lower() == "original"
        cle = (int(m.group(2)), not authentique, int(m.group(3)))
        # Certaines archives contiennent le jeu en double : on garde la première copie.
        trouves.setdefault(cle, Echantillon(chemin, cle[0], cle[2], authentique))

    if not trouves:
        raise FileNotFoundError(
            f"Aucune image 'original_*' ou 'forgeries_*' sous {dossier}. "
            "Voir data/README.md."
        )
    return [trouves[c] for c in sorted(trouves)]


def resumer(echantillons) -> dict:
    """Compte les signatures et signale les écarts avec le jeu CEDAR complet."""
    authentiques = Counter(e.signataire for e in echantillons if e.authentique)
    imitations = Counter(e.signataire for e in echantillons if not e.authentique)
    signataires = sorted(set(authentiques) | set(imitations))
    incomplets = [
        s for s in signataires
        if authentiques[s] != PAR_CLASSE_CEDAR or imitations[s] != PAR_CLASSE_CEDAR
    ]
    return {
        "signataires": len(signataires),
        "authentiques": sum(authentiques.values()),
        "imitations": sum(imitations.values()),
        "incomplets": incomplets,
        "complet": len(signataires) == SIGNATAIRES_CEDAR and not incomplets,
    }


def lire_image(chemin) -> np.ndarray:
    """Lit une image en niveaux de gris (compatible avec les chemins accentués)."""
    octets = np.fromfile(str(chemin), dtype=np.uint8)
    image = cv2.imdecode(octets, cv2.IMREAD_GRAYSCALE) if octets.size else None
    if image is None:
        raise ValueError(f"Image illisible : {chemin}")
    return image


def ecrire_image(chemin, image: np.ndarray) -> None:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ok, tampon = cv2.imencode(chemin.suffix, image)
    if not ok:
        raise ValueError(f"Écriture impossible : {chemin}")
    tampon.tofile(str(chemin))
