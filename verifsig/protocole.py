"""Protocole d'évaluation : qui sert à entraîner, qui sert à tester.

Règles :
  * les plis séparent des SIGNATAIRES : une personne testée n'a jamais servi
    à l'entraînement ;
  * une signature prise comme référence n'est jamais utilisée comme requête ;
  * les tirages sont reproductibles (graine fixe).
"""

from dataclasses import dataclass

import numpy as np

from .config import Config

AUTHENTIQUE = "authentique"
IMITATION = "imitation"      # imitation volontaire de la personne (cas difficile)
ALEATOIRE = "aleatoire"      # signature d'une autre personne (cas facile)


@dataclass(frozen=True)
class Essai:
    signataire: int
    tirage: int
    references: tuple    # indices des signatures de référence
    requete: int         # indice de la signature à vérifier
    type: str

    @property
    def cible(self) -> int:
        return int(self.type == AUTHENTIQUE)


def plis_par_signataire(signataires, n_plis: int, graine: int) -> list[list[int]]:
    signataires = np.array(sorted(set(signataires)))
    if len(signataires) < n_plis:
        raise ValueError(f"Il faut au moins {n_plis} signataires, {len(signataires)} trouvé(s).")
    np.random.default_rng(graine).shuffle(signataires)
    return [sorted(int(s) for s in pli) for pli in np.array_split(signataires, n_plis)]


def essais_entrainement(echantillons, signataires, config: Config) -> list[Essai]:
    """Essais d'apprentissage : authentiques, imitations et autres personnes.

    Sans les signatures d'autres personnes, un SVM à noyau n'apprend rien des cas
    très éloignés des références et peut les accepter.
    """
    return construire_essais(echantillons, signataires, config, avec_aleatoires=True,
                             max_aleatoires=config.n_aleatoires_entrainement)


def construire_essais(echantillons, signataires, config: Config,
                      avec_aleatoires: bool = False,
                      max_aleatoires: int | None = None) -> list[Essai]:
    """Construit les essais des signataires demandés.

    Les imitations aléatoires (une signature authentique d'une autre personne du
    même groupe) ne sont ajoutées que si `avec_aleatoires` est vrai ;
    `max_aleatoires` en limite le nombre par signataire et par tirage.
    """
    signataires = sorted(set(signataires))
    authentiques = {s: [] for s in signataires}
    imitations = {s: [] for s in signataires}
    for i, e in enumerate(echantillons):
        if e.signataire in authentiques:
            (authentiques if e.authentique else imitations)[e.signataire].append(i)

    essais = []
    for s in signataires:
        if len(authentiques[s]) <= config.n_references:
            raise ValueError(
                f"Signataire {s} : {len(authentiques[s])} signatures authentiques, "
                f"il en faut plus de {config.n_references}."
            )
        for t in range(config.n_tirages):
            rng = np.random.default_rng([config.graine, s, t])
            refs = tuple(sorted(int(i) for i in rng.choice(
                authentiques[s], config.n_references, replace=False)))
            essais += [Essai(s, t, refs, i, AUTHENTIQUE)
                       for i in authentiques[s] if i not in refs]
            essais += [Essai(s, t, refs, i, IMITATION) for i in imitations[s]]
            if avec_aleatoires:
                autres = [a for a in signataires if a != s]
                if max_aleatoires is not None and max_aleatoires < len(autres):
                    autres = sorted(int(a) for a in
                                    rng.choice(autres, max_aleatoires, replace=False))
                essais += [Essai(s, t, refs, int(rng.choice(authentiques[autre])), ALEATOIRE)
                           for autre in autres]
    return essais
