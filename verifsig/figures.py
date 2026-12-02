"""Toutes les figures du rapport (matplotlib)."""

import matplotlib

matplotlib.use("Agg")  # écriture directe dans des fichiers, sans fenêtre

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .evaluation import eer, far_frr
from .protocole import ALEATOIRE, AUTHENTIQUE, IMITATION

# Palette lisible aussi par les personnes daltoniennes ; ordre fixe.
COULEURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
GRIS = "#52514e"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
})


def _enregistrer(fig, chemin):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def courbes_roc(liste_resultats, chemin):
    """Courbes ROC de un à quatre modèles, avec le point EER de chacun."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for r, couleur, style in zip(liste_resultats, COULEURS, ("-", "--", "-.", ":")):
        m = r.masque()
        cibles, scores = r.cibles()[m], r.scores[m]
        fpr, tpr, _ = roc_curve(cibles, scores)
        mesures = r.mesures()
        ax.plot(fpr, tpr, color=couleur, linestyle=style,
                label=f"{r.modele} : AUC {mesures['AUC']:.3f}, EER {mesures['EER']:.1%}")
        taux = eer(cibles, scores)[0]
        ax.plot(taux, 1 - taux, "o", color=couleur, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
    ax.plot([0, 1], [0, 1], color=GRIS, linewidth=1, alpha=0.5)
    ax.plot([0, 0.5], [1, 0.5], color=GRIS, linewidth=1, linestyle=":", alpha=0.6)
    ax.text(0.52, 0.46, "FAR = FRR", color=GRIS, fontsize=8)
    ax.set(xlabel="Taux de fausses acceptations (FAR)",
           ylabel="Taux d'acceptation des authentiques (1 - FRR)",
           title="Courbe ROC (imitations volontaires)", xlim=(-0.01, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    _enregistrer(fig, chemin)


def far_frr_selon_seuil(resultats, chemin):
    m = resultats.masque()
    cibles, scores = resultats.cibles()[m], resultats.scores[m]
    bas, haut = np.quantile(scores, [0.002, 0.998])
    seuils = np.linspace(bas, haut, 400)
    taux = np.array([far_frr(cibles, scores, s) for s in seuils])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(seuils, taux[:, 0], color=COULEURS[0], label="FAR (imitations acceptées)")
    ax.plot(seuils, taux[:, 1], color=COULEURS[1], linestyle="--",
            label="FRR (authentiques rejetées)")
    ax.axvline(0, color=GRIS, linewidth=1)
    ax.text(0, 1.01, " seuil retenu", color=GRIS, fontsize=8, va="bottom")
    ax.set(xlabel="Seuil de décision (score recentré)", ylabel="Taux d'erreur", ylim=(0, 1))
    ax.set_title(f"FAR et FRR selon le seuil - modèle {resultats.modele}", pad=16)
    ax.legend(loc="center right")
    _enregistrer(fig, chemin)


def distribution_scores(resultats, chemin):
    types = np.array([e.type for e in resultats.essais])
    bas, haut = np.quantile(resultats.scores, [0.002, 0.998])
    classes = np.linspace(bas, haut, 60)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for type_, nom, couleur, style in (
        (AUTHENTIQUE, "authentiques", COULEURS[0], "-"),
        (IMITATION, "imitations", COULEURS[1], "--"),
        (ALEATOIRE, "autres personnes", COULEURS[2], "-."),
    ):
        valeurs = resultats.scores[types == type_]
        if valeurs.size:
            ax.hist(np.clip(valeurs, bas, haut), bins=classes, density=True,
                    histtype="step", linewidth=2, linestyle=style, color=couleur, label=nom)
    ax.axvline(0, color=GRIS, linewidth=1)
    ax.set(xlabel="Score recentré (accepté à droite de 0)", ylabel="Densité",
           title=f"Distribution des scores - modèle {resultats.modele}")
    ax.legend()
    _enregistrer(fig, chemin)


def erreur_par_signataire(tableau, chemin):
    """Barres de l'EER de chaque signataire, du plus difficile au plus facile."""
    trie = tableau.sort_values("EER", ascending=False)
    fig, ax = plt.subplots(figsize=(max(7, 0.18 * len(trie)), 4))
    ax.bar(range(len(trie)), trie["EER"], width=0.75, color=COULEURS[0])
    ax.axhline(trie["EER"].mean(), color=GRIS, linewidth=1, linestyle="--")
    ax.text(len(trie) - 0.5, trie["EER"].mean(), f"moyenne {trie['EER'].mean():.1%}",
            ha="right", va="bottom", color=GRIS, fontsize=8)
    ax.set_xticks(range(len(trie)), trie["signataire"], rotation=90, fontsize=6)
    ax.set(xlabel="Signataire", ylabel="EER", title="Taux d'égale erreur par signataire")
    ax.grid(axis="x", visible=False)
    _enregistrer(fig, chemin)


def planche_erreurs(cas, representations, titre, chemin):
    """Une ligne par erreur : trois références, puis la signature mal classée."""
    n_refs = min(3, len(cas[0][0].references))
    fig, axes = plt.subplots(len(cas), n_refs + 1, squeeze=False,
                             figsize=(2.4 * (n_refs + 1), 1.75 * len(cas) + 0.5))
    for ligne, (essai, score) in zip(axes, cas):
        indices = [*essai.references[:n_refs], essai.requete]
        for colonne, (ax, i) in enumerate(zip(ligne, indices)):
            ax.imshow(~representations[i]["image"], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            requete = colonne == n_refs
            for bord in ax.spines.values():
                bord.set_visible(True)
                bord.set_color(COULEURS[1] if requete else "#c8c7c0")
                bord.set_linewidth(2 if requete else 1)
            texte = (f"signataire {essai.signataire} - score {score:+.2f}" if requete
                     else f"référence {colonne + 1}")
            ax.set_title(texte, fontsize=8)
    fig.suptitle(titre)
    _enregistrer(fig, chemin)


def etapes_pretraitement(image, sig, chemin):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, donnees, titre in zip(
        axes, (image, ~sig.recadree, ~sig.normalisee),
        ("Scan d'origine", "Binarisée et recadrée", "Normalisée"),
    ):
        ax.imshow(donnees, cmap="gray")
        ax.set_title(titre)
        ax.axis("off")
    _enregistrer(fig, chemin)
