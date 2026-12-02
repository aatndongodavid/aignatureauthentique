"""Test de bout en bout sur un petit jeu synthétique."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from verifsig.caracteristiques import GROUPES, extraire
from verifsig.config import Config
from verifsig.donnees import indexer
from verifsig.evaluation import validation_croisee
from verifsig.modeles import ComparateurCaracteristiques
from verifsig.protocole import (ALEATOIRE, construire_essais, essais_entrainement,
                                plis_par_signataire)
from verifsig.synthetique import generer
from verifsig.systeme import Verificateur

CONFIG = Config(n_references=3, n_plis=3, n_plis_internes=2, n_tirages=1)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporaire = tempfile.TemporaryDirectory()
        cls.dossier = generer(cls.temporaire.name, n_signataires=6, n_par_classe=6)
        cls.echantillons = indexer(cls.dossier)
        cls.representations = extraire(cls.echantillons, CONFIG, cache=False, n_jobs=1)

    @classmethod
    def tearDownClass(cls):
        cls.temporaire.cleanup()

    def test_indexation(self):
        self.assertEqual(len(self.echantillons), 6 * 6 * 2)

    def test_plis_disjoints_et_complets(self):
        plis = plis_par_signataire(range(1, 56), 5, 42)
        self.assertEqual(sorted(s for p in plis for s in p), list(range(1, 56)))
        self.assertEqual([len(p) for p in plis], [11] * 5)

    def test_aucune_fuite_dans_les_essais(self):
        essais = construire_essais(self.echantillons, [1, 2, 3], CONFIG, avec_aleatoires=True)
        for e in essais:
            self.assertNotIn(e.requete, e.references)
            for i in e.references:
                self.assertTrue(self.echantillons[i].authentique)
                self.assertEqual(self.echantillons[i].signataire, e.signataire)
            meme_personne = self.echantillons[e.requete].signataire == e.signataire
            self.assertEqual(meme_personne, e.type != ALEATOIRE)

    def test_chaque_signataire_est_teste_une_fois(self):
        for nom in ("distance", "logistique", "svm"):
            with self.subTest(nom):
                r = validation_croisee(nom, self.echantillons, self.representations,
                                       CONFIG, journal=lambda _: None)
                par_pli = [e.signataire for e in r.essais if e.type == "imitation"]
                self.assertEqual(len(par_pli), 6 * 6)
                self.assertTrue(0 <= r.mesures()["EER"] <= 1)

    def test_dissimilarites_sans_valeurs_demesurees(self):
        """Une forme absente de l'entraînement ne doit pas faire exploser les distances."""
        app = essais_entrainement(self.echantillons, [1, 2, 3], CONFIG)
        comparateur = ComparateurCaracteristiques().ajuster(self.representations, app)
        representations = [dict(r) for r in self.representations]
        profils = representations[0]["profils"]
        for i, r in enumerate(representations):
            if self.echantillons[i].signataire <= 3:
                r["profils"] = np.where(np.arange(len(profils)) == 0, 0, r["profils"])
        x = comparateur.ajuster(representations, app).transformer(
            self.representations, construire_essais(self.echantillons, [4], CONFIG))
        colonne = 4 * GROUPES.index("profils")
        self.assertLessEqual(x[:, colonne:colonne + 2].max(), 1.0)

    def test_systeme_enregistre_puis_recharge(self):
        systeme = Verificateur.entrainer(self.echantillons, "logistique", CONFIG)
        chemins = [e.chemin for e in self.echantillons if e.signataire == 1 and e.authentique]
        avant = systeme.verifier(chemins[:3], chemins[3])
        fichier = Path(self.temporaire.name) / "systeme.joblib"
        systeme.sauvegarder(fichier)
        apres = Verificateur.charger(fichier).verifier(chemins[:3], chemins[3])
        self.assertAlmostEqual(avant.score, apres.score)

    def test_siamois(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch absent")
        r = validation_croisee("siamois", self.echantillons, self.representations, CONFIG,
                               {"epoques": 1, "triplets_par_signataire": 8},
                               journal=lambda _: None)
        self.assertTrue(0 <= r.mesures()["EER"] <= 1)


if __name__ == "__main__":
    unittest.main()
