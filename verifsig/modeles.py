"""Modèles de décision, indépendants du signataire.

Tous suivent la même interface :
    entrainer(representations, essais)
    scores(representations, essais) -> tableau (plus haut = plus probablement authentique)

On compare la requête à chaque référence, famille par famille. Les distances sont
ensuite rapportées à la variabilité habituelle de la personne (distance moyenne
entre ses propres références) : quelqu'un qui signe de façon très variable doit
être jugé avec plus de tolérance.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .caracteristiques import GROUPES
from .protocole import AUTHENTIQUE

EPS = 1e-6


def distances(groupe: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances entre chaque ligne de `a` et chaque ligne de `b`."""
    x, y = a[:, None, :], b[None, :, :]
    if groupe == "hog":  # distance cosinus
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + EPS)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + EPS)
        return np.clip(1.0 - an @ bn.T, 0.0, 2.0)
    if groupe == "lbp":  # distance du chi-deux entre histogrammes
        return 0.5 * np.sum((x - y) ** 2 / (x + y + EPS), axis=2)
    return np.mean(np.abs(x - y), axis=2)  # L1 moyenne


class ComparateurCaracteristiques:
    """Transforme chaque essai en un vecteur de dissimilarités."""

    # Familles dont les composantes ont des unités différentes : à centrer-réduire.
    # Les profils sont des proportions de même unité : les diviser par leur écart-type
    # ferait exploser les bandes presque toujours vides (bords de l'image).
    A_NORMALISER = ("geometrie", "squelette")

    def ajuster(self, representations, essais):
        indices = sorted({i for e in essais for i in (*e.references, e.requete)
                          if e.type == AUTHENTIQUE})
        self.stats_ = {}
        for g in self.A_NORMALISER:
            matrice = np.stack([representations[i][g] for i in indices])
            ecart = matrice.std(axis=0)
            # Une mesure constante à l'entraînement n'est pas réduite.
            self.stats_[g] = (matrice.mean(axis=0), np.where(ecart > 1e-3, ecart, 1.0))
        return self

    def _matrice(self, representations, indices, groupe):
        m = np.stack([representations[i][groupe] for i in indices])
        if groupe in self.stats_:
            moyenne, ecart = self.stats_[groupe]
            m = (m - moyenne) / ecart
        return m

    def transformer(self, representations, essais) -> np.ndarray:
        """Pour chaque famille : [min, moyenne, min relatif, moyenne relative],
        puis l'écart réduit moyen des mesures géométriques et du squelette."""
        blocs: dict[tuple, list[int]] = {}
        for n, e in enumerate(essais):
            blocs.setdefault(e.references, []).append(n)

        sortie = np.zeros((len(essais), 4 * len(GROUPES) + 2), dtype=np.float32)
        for refs, positions in blocs.items():
            requetes = [essais[n].requete for n in positions]
            for k, g in enumerate(GROUPES):
                r = self._matrice(representations, refs, g)
                q = self._matrice(representations, requetes, g)
                entre_refs = distances(g, r, r)
                if len(refs) > 1:
                    intra = entre_refs[~np.eye(len(refs), dtype=bool)].mean()
                else:
                    intra = 1.0  # une seule référence : variabilité inconnue
                d = distances(g, q, r)
                mini, moyenne = d.min(axis=1), d.mean(axis=1)
                sortie[positions, 4 * k:4 * k + 4] = np.stack(
                    [mini, moyenne, mini / (intra + EPS), moyenne / (intra + EPS)], axis=1)
            for k, g in enumerate(("geometrie", "squelette")):
                r = self._matrice(representations, refs, g)
                q = self._matrice(representations, requetes, g)
                # Plancher sur l'écart-type : avec peu de références il peut être quasi nul.
                z = np.abs(q - r.mean(axis=0)) / np.maximum(r.std(axis=0), 0.25)
                sortie[positions, 4 * len(GROUPES) + k] = z.mean(axis=1)
        return sortie


class ModeleDistance:
    """Référence sans apprentissage : moyenne des distances relatives."""

    nom = "distance"

    def entrainer(self, representations, essais):
        self.comparateur = ComparateurCaracteristiques().ajuster(representations, essais)
        return self

    def scores(self, representations, essais) -> np.ndarray:
        x = self.comparateur.transformer(representations, essais)
        relatives = x[:, 3:4 * len(GROUPES):4]  # moyenne relative de chaque famille
        return -relatives.mean(axis=1)


class ModeleAppris:
    """Classifieur (SVM ou régression logistique) sur les vecteurs de dissimilarités."""

    def __init__(self, nom: str, graine: int = 42):
        self.nom = nom
        if nom == "svm":
            classifieur = SVC(C=1.0, gamma="scale", class_weight="balanced")
        elif nom == "logistique":
            classifieur = LogisticRegression(max_iter=2000, class_weight="balanced",
                                             random_state=graine)
        else:
            raise ValueError(f"Classifieur inconnu : {nom}")
        self.classifieur = make_pipeline(StandardScaler(), classifieur)

    def entrainer(self, representations, essais):
        self.comparateur = ComparateurCaracteristiques().ajuster(representations, essais)
        x = self.comparateur.transformer(representations, essais)
        self.classifieur.fit(x, [e.cible for e in essais])
        return self

    def scores(self, representations, essais) -> np.ndarray:
        x = self.comparateur.transformer(representations, essais)
        return self.classifieur.decision_function(x)


NOMS_MODELES = ("distance", "logistique", "svm", "siamois")


def creer_modele(nom: str, graine: int = 42, **options):
    if nom == "distance":
        return ModeleDistance()
    if nom in ("logistique", "svm"):
        return ModeleAppris(nom, graine)
    if nom == "siamois":
        from .siamois import ModeleSiamois  # import tardif : PyTorch est optionnel
        return ModeleSiamois(graine=graine, **options)
    raise ValueError(f"Modèle inconnu : {nom}. Choix : {', '.join(NOMS_MODELES)}")
