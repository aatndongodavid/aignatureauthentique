"""Le système utilisable : quelques références + une signature -> décision."""

from dataclasses import dataclass
from pathlib import Path

import joblib

from .caracteristiques import VERSION, decrire, extraire
from .config import Config
from .donnees import lire_image
from .evaluation import choisir_seuil
from .modeles import creer_modele
from .protocole import AUTHENTIQUE, Essai, essais_entrainement


@dataclass
class Decision:
    authentique: bool
    score: float      # distance signée au seuil : positif = accepté

    def __str__(self):
        verdict = "AUTHENTIQUE" if self.authentique else "IMITATION PROBABLE"
        return f"{verdict} (score {self.score:+.3f}, seuil 0)"


class Verificateur:
    def __init__(self, modele, seuil: float, config: Config):
        self.modele = modele
        self.seuil = seuil
        self.config = config

    @classmethod
    def entrainer(cls, echantillons, nom: str = "svm", config: Config = Config(),
                  options: dict | None = None):
        """Entraîne sur tous les signataires fournis et fixe le seuil."""
        options = options or {}
        representations = extraire(echantillons, config)
        signataires = sorted({e.signataire for e in echantillons})
        seuil = choisir_seuil(nom, echantillons, representations, signataires, config, options)
        modele = creer_modele(nom, config.graine, **options)
        modele.entrainer(representations, essais_entrainement(echantillons, signataires, config))
        return cls(modele, seuil, config)

    def verifier(self, references, requete) -> Decision:
        """`references` : chemins de signatures authentiques ; `requete` : à vérifier."""
        if len(references) < 2:
            raise ValueError("Fournissez au moins deux signatures de référence.")
        representations = [decrire(lire_image(p), self.config)
                           for p in [*references, requete]]
        n = len(references)
        essai = Essai(0, 0, tuple(range(n)), n, AUTHENTIQUE)  # le type n'est pas lu
        score = float(self.modele.scores(representations, [essai])[0]) - self.seuil
        return Decision(score >= 0, score)

    def sauvegarder(self, chemin):
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": VERSION, "systeme": self}, chemin)

    @classmethod
    def charger(cls, chemin) -> "Verificateur":
        """Attention : ne chargez que des modèles que vous avez produits vous-mêmes
        (le format joblib peut exécuter du code à l'ouverture)."""
        contenu = joblib.load(chemin)
        if contenu["version"] != VERSION:
            raise ValueError("Modèle créé avec d'anciennes caractéristiques : réentraînez-le.")
        return contenu["systeme"]
