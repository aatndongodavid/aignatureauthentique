"""Extension apprentissage profond : réseau siamois avec perte par triplets.

Le réseau apprend un espace où deux signatures authentiques d'une même personne
sont proches, et une imitation éloignée. Il est entraîné uniquement sur les
signataires d'entraînement.

Sans carte graphique, l'entraînement est lent : commencez avec peu d'époques.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .protocole import AUTHENTIQUE, IMITATION

TAILLE_ENTREE = (75, 110)  # moitié de l'image normalisée, pour rester rapide sur CPU


class Encodeur(nn.Module):
    def __init__(self, dimension: int = 64):
        super().__init__()

        def bloc(entree, sortie):
            return nn.Sequential(
                nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
                nn.GroupNorm(4, sortie), nn.ReLU(), nn.MaxPool2d(2),
            )

        self.convolutions = nn.Sequential(bloc(1, 16), bloc(16, 32), bloc(32, 64), bloc(64, 64))
        self.reduction = nn.AdaptiveAvgPool2d((3, 5))
        self.projection = nn.Linear(64 * 3 * 5, dimension)

    def forward(self, x):
        x = self.reduction(self.convolutions(x)).flatten(1)
        return F.normalize(self.projection(x), dim=1)


def _tenseur(representations) -> torch.Tensor:
    images = np.stack([r["image"] for r in representations]).astype(np.float32)
    t = torch.from_numpy(images)[:, None]
    return F.interpolate(t, size=TAILLE_ENTREE, mode="area")


class ModeleSiamois:
    nom = "siamois"

    def __init__(self, graine: int = 42, epoques: int = 10, taille_lot: int = 32,
                 pas: float = 1e-3, marge: float = 0.4, triplets_par_signataire: int = 64):
        self.graine = graine
        self.epoques = epoques
        self.taille_lot = taille_lot
        self.pas = pas
        self.marge = marge
        self.triplets_par_signataire = triplets_par_signataire

    def entrainer(self, representations, essais):
        torch.manual_seed(self.graine)
        rng = np.random.default_rng(self.graine)
        self.appareil = "cuda" if torch.cuda.is_available() else "cpu"

        authentiques, imitations = {}, {}
        for e in essais:
            if e.type == AUTHENTIQUE:
                authentiques.setdefault(e.signataire, set()).update((*e.references, e.requete))
            elif e.type == IMITATION:
                imitations.setdefault(e.signataire, set()).add(e.requete)
        signataires = sorted(set(authentiques) & set(imitations))

        indices = sorted(set().union(*authentiques.values(), *imitations.values()))
        position = {i: n for n, i in enumerate(indices)}
        images = _tenseur([representations[i] for i in indices])

        self.reseau = Encodeur().to(self.appareil)
        optimiseur = torch.optim.Adam(self.reseau.parameters(), lr=self.pas, weight_decay=1e-4)

        for _ in range(self.epoques):
            triplets = []
            for s in signataires:
                vraies = sorted(authentiques[s])
                fausses = sorted(imitations[s])
                for _ in range(self.triplets_par_signataire):
                    ancre, positif = rng.choice(vraies, 2, replace=False)
                    negatif = rng.choice(fausses)
                    triplets.append([position[int(ancre)], position[int(positif)],
                                     position[int(negatif)]])
            triplets = rng.permutation(triplets)

            self.reseau.train()
            for debut in range(0, len(triplets), self.taille_lot):
                lot = torch.from_numpy(triplets[debut:debut + self.taille_lot])
                x = images[lot.T.reshape(-1)].to(self.appareil)
                ancres, positifs, negatifs = self.reseau(x).chunk(3)
                perte = F.triplet_margin_loss(ancres, positifs, negatifs, margin=self.marge)
                optimiseur.zero_grad()
                perte.backward()
                optimiseur.step()
        return self

    @torch.no_grad()
    def scores(self, representations, essais) -> np.ndarray:
        indices = sorted({i for e in essais for i in (*e.references, e.requete)})
        position = {i: n for n, i in enumerate(indices)}
        self.reseau.eval()
        images = _tenseur([representations[i] for i in indices])
        vecteurs = torch.cat([
            self.reseau(images[d:d + 128].to(self.appareil)).cpu()
            for d in range(0, len(images), 128)
        ]).numpy()

        resultat = np.zeros(len(essais))
        for n, e in enumerate(essais):
            refs = vecteurs[[position[i] for i in e.references]]
            ecart = np.linalg.norm(refs - vecteurs[position[e.requete]], axis=1).mean()
            if len(refs) > 1:
                croisees = np.linalg.norm(refs[:, None] - refs[None], axis=2)
                intra = croisees[~np.eye(len(refs), dtype=bool)].mean()
            else:
                intra = 0.0
            # L'ajout de la marge évite de diviser par une variabilité quasi nulle.
            resultat[n] = -ecart / (intra + self.marge)
        return resultat
