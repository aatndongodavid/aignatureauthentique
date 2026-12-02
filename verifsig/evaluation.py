"""Mesures d'erreur et validation croisée.

FAR : proportion d'imitations acceptées (fausses acceptations).
FRR : proportion de signatures authentiques rejetées (faux rejets).
EER : taux d'erreur au seuil où FAR = FRR.
Convention : une signature est acceptée si score >= seuil.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .config import Config
from .modeles import creer_modele
from .protocole import (ALEATOIRE, IMITATION, construire_essais, essais_entrainement,
                        plis_par_signataire)


def far_frr(cibles, scores, seuil: float) -> tuple[float, float]:
    cibles = np.asarray(cibles, dtype=bool)
    accepte = np.asarray(scores) >= seuil
    far = float(accepte[~cibles].mean()) if (~cibles).any() else float("nan")
    frr = float((~accepte[cibles]).mean()) if cibles.any() else float("nan")
    return far, frr


def eer(cibles, scores) -> tuple[float, float]:
    """Renvoie (EER, seuil), avec interpolation entre les deux points encadrants."""
    fpr, tpr, seuils = roc_curve(cibles, scores, drop_intermediate=False)
    ecart = fpr - (1 - tpr)  # croît de -1 à +1
    i = int(np.argmax(ecart >= 0))
    j = max(i - 1, 0)
    poids = 0.0 if ecart[i] == ecart[j] else -ecart[j] / (ecart[i] - ecart[j])
    taux = fpr[j] + poids * (fpr[i] - fpr[j])
    if not np.isfinite(seuils[j]):
        seuil = seuils[i]
    else:
        seuil = seuils[j] + poids * (seuils[i] - seuils[j])
    return float(taux), float(seuil)


@dataclass
class Resultats:
    modele: str
    essais: list              # tous les essais de test, tous plis confondus
    scores: np.ndarray        # scores recentrés : le seuil de décision est 0
    plis: list                # une ligne de mesures par pli

    def masque(self, negatifs: str = IMITATION) -> np.ndarray:
        """Essais authentiques plus un type de négatifs (imitations ou aléatoires)."""
        autre = ALEATOIRE if negatifs == IMITATION else IMITATION
        return np.array([e.type != autre for e in self.essais])

    def cibles(self) -> np.ndarray:
        return np.array([e.cible for e in self.essais])

    def mesures(self) -> dict:
        m = self.masque()
        c, s = self.cibles()[m], self.scores[m]
        far, frr = far_frr(c, s, 0.0)
        taux, _ = eer(c, s)
        resultat = {
            "modele": self.modele,
            "FAR": far,
            "FRR": frr,
            "exactitude_equilibree": 1 - (far + frr) / 2,
            "EER": taux,
            "AUC": float(roc_auc_score(c, s)),
            "EER_moyen_plis": float(np.mean([p["EER"] for p in self.plis])),
            "EER_ecart_type_plis": float(np.std([p["EER"] for p in self.plis])),
        }
        types = np.array([e.type for e in self.essais])
        if (types == ALEATOIRE).any():
            resultat["FAR_aleatoires"] = float((self.scores[types == ALEATOIRE] >= 0).mean())
        return resultat


def choisir_seuil(nom, echantillons, representations, signataires, config, options) -> float:
    """Seuil EER mesuré par validation croisée interne sur les seuls signataires
    d'entraînement : le test n'intervient jamais dans ce choix."""
    n_plis = min(config.n_plis_internes, len(signataires))
    cibles, scores = [], []
    for validation in plis_par_signataire(signataires, n_plis, config.graine + 1):
        app = [s for s in signataires if s not in validation]
        modele = creer_modele(nom, config.graine, **options)
        modele.entrainer(representations, essais_entrainement(echantillons, app, config))
        essais = construire_essais(echantillons, validation, config)
        scores.append(modele.scores(representations, essais))
        cibles.append([e.cible for e in essais])
    return eer(np.concatenate(cibles), np.concatenate(scores))[1]


def validation_croisee(nom, echantillons, representations, config: Config = Config(),
                       options: dict | None = None, journal=print) -> Resultats:
    """Chaque signataire est testé exactement une fois, par un modèle qui ne l'a pas vu."""
    options = options or {}
    signataires = sorted({e.signataire for e in echantillons})
    plis = plis_par_signataire(signataires, config.n_plis, config.graine)
    tous_essais, tous_scores, lignes = [], [], []

    for n, test in enumerate(plis, 1):
        app = [s for s in signataires if s not in test]
        seuil = choisir_seuil(nom, echantillons, representations, app, config, options)
        modele = creer_modele(nom, config.graine, **options)
        modele.entrainer(representations, essais_entrainement(echantillons, app, config))
        essais = construire_essais(echantillons, test, config, avec_aleatoires=True)
        scores = modele.scores(representations, essais) - seuil

        m = np.array([e.type != ALEATOIRE for e in essais])
        cibles = np.array([e.cible for e in essais])[m]
        far, frr = far_frr(cibles, scores[m], 0.0)
        taux, _ = eer(cibles, scores[m])
        lignes.append({"pli": n, "signataires_test": len(test), "seuil": seuil,
                       "FAR": far, "FRR": frr, "EER": taux})
        journal(f"  pli {n}/{len(plis)} : FAR {far:6.2%}  FRR {frr:6.2%}  EER {taux:6.2%}")
        tous_essais += essais
        tous_scores.append(scores)

    return Resultats(nom, tous_essais, np.concatenate(tous_scores), lignes)
