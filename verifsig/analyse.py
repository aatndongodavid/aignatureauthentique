"""Analyse des erreurs : qui, quoi, et pourquoi."""

import numpy as np
import pandas as pd

from . import figures
from .caracteristiques import GROUPES
from .evaluation import Resultats, eer, far_frr
from .modeles import ComparateurCaracteristiques, distances
from .protocole import AUTHENTIQUE, IMITATION


def tableau_par_signataire(resultats: Resultats, representations) -> pd.DataFrame:
    """Erreurs de chaque signataire et facteurs qui pourraient les expliquer."""
    m = resultats.masque()
    essais = [e for e, garde in zip(resultats.essais, m) if garde]
    scores = resultats.scores[m]
    cibles = resultats.cibles()[m]
    signataires = np.array([e.signataire for e in essais])
    comparateur = ComparateurCaracteristiques().ajuster(representations, essais)

    lignes = []
    for s in np.unique(signataires):
        choix = signataires == s
        far, frr = far_frr(cibles[choix], scores[choix], 0.0)
        vraies = sorted({i for e in essais if e.signataire == s and e.type == AUTHENTIQUE
                         for i in (e.requete, *e.references)})
        # Variabilité : distance moyenne entre les signatures authentiques de la personne.
        variabilite = []
        for g in GROUPES:
            x = comparateur._matrice(representations, vraies, g)
            d = distances(g, x, x)
            variabilite.append(d[~np.eye(len(x), dtype=bool)].mean())
        lignes.append({
            "signataire": int(s),
            "EER": eer(cibles[choix], scores[choix])[0],
            "FAR": far,
            "FRR": frr,
            "variabilite_hog": variabilite[GROUPES.index("hog")],
            "variabilite_geometrie": variabilite[GROUPES.index("geometrie")],
            "densite_encre": np.mean([representations[i]["image"].mean() for i in vraies]),
            "allongement": np.mean([representations[i]["geometrie"][0] for i in vraies]),
        })
    return pd.DataFrame(lignes)


def pires_erreurs(resultats: Resultats, type_: str, n: int = 6) -> list:
    """Les erreurs les plus franches, une seule par signature mal classée."""
    candidats = [
        (e, float(s)) for e, s in zip(resultats.essais, resultats.scores)
        if e.type == type_ and ((s >= 0) != (type_ == AUTHENTIQUE))
    ]
    candidats.sort(key=lambda c: c[1], reverse=(type_ == IMITATION))
    vus, choisis = set(), []
    for essai, score in candidats:
        if essai.requete not in vus:
            vus.add(essai.requete)
            choisis.append((essai, score))
        if len(choisis) == n:
            break
    return choisis


def analyser(resultats: Resultats, echantillons, representations, dossier) -> pd.DataFrame:
    """Écrit les tableaux et les planches d'erreurs dans `dossier`."""
    tableau = tableau_par_signataire(resultats, representations)
    tableau.sort_values("EER", ascending=False).to_csv(
        dossier / "erreurs_par_signataire.csv", index=False, float_format="%.4f")
    figures.erreur_par_signataire(tableau, dossier / "erreur_par_signataire.png")

    facteurs = ["variabilite_hog", "variabilite_geometrie", "densite_encre", "allongement"]
    # Corrélation de rang de Spearman : insensible aux valeurs extrêmes.
    correlations = tableau[["EER", *facteurs]].rank().corr()["EER"].drop("EER")
    correlations.to_csv(dossier / "correlations_erreur.csv", header=["correlation_avec_EER"],
                        index_label="facteur", float_format="%.3f")

    lignes = []
    for type_, nom, titre in (
        (IMITATION, "fausses_acceptations", "Imitations acceptées à tort"),
        (AUTHENTIQUE, "faux_rejets", "Signatures authentiques rejetées à tort"),
    ):
        cas = pires_erreurs(resultats, type_)
        if cas:
            figures.planche_erreurs(cas, representations, titre, dossier / f"{nom}.png")
        lignes += [{
            "erreur": nom, "signataire": e.signataire, "score": s,
            "requete": echantillons[e.requete].chemin.name,
            "references": " ".join(echantillons[i].chemin.name for i in e.references),
        } for e, s in cas]
    pd.DataFrame(lignes).to_csv(dossier / "pires_erreurs.csv", index=False, float_format="%.3f")
    return tableau
