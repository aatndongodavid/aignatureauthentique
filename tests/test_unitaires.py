import unittest

import numpy as np

from verifsig.caracteristiques import GROUPES, decrire
from verifsig.config import Config
from verifsig.evaluation import eer, far_frr
from verifsig.pretraitement import normaliser, pretraiter, supprimer_taches


def image_test():
    image = np.full((200, 400), 240, dtype=np.uint8)
    image[80:90, 50:300] = 30      # un trait horizontal
    image[60:150, 150:158] = 30    # un trait vertical
    return image


class TestPretraitement(unittest.TestCase):
    def test_recadrage_et_taille(self):
        sig = pretraiter(image_test())
        self.assertEqual(sig.normalisee.shape, (150, 220))
        self.assertAlmostEqual(sig.recadree.shape[1], 250, delta=3)
        self.assertAlmostEqual(sig.recadree.shape[0], 90, delta=3)

    def test_proportions_conservees(self):
        carre = np.ones((50, 50), dtype=bool)
        sortie = normaliser(carre, 150, 220, 5)
        self.assertEqual(sortie.any(axis=0).sum(), sortie.any(axis=1).sum())

    def test_taches_supprimees(self):
        masque = np.zeros((50, 50), dtype=bool)
        masque[10:20, 10:20] = True
        masque[40, 40] = True
        self.assertEqual(supprimer_taches(masque, 20).sum(), 100)

    def test_image_vide_refusee(self):
        with self.assertRaises(ValueError):
            pretraiter(np.full((100, 100), 255, dtype=np.uint8))

    def test_fond_sans_influence(self):
        """Changer la teinte du fond ne doit pas changer la représentation."""
        clair, sombre = image_test(), image_test()
        sombre[sombre == 240] = 200
        a, b = decrire(clair), decrire(sombre)
        for g in GROUPES:
            np.testing.assert_allclose(a[g], b[g])


class TestCaracteristiques(unittest.TestCase):
    def test_valeurs_finies(self):
        r = decrire(image_test(), Config())
        for g in GROUPES:
            self.assertTrue(np.isfinite(r[g]).all(), g)


class TestMesures(unittest.TestCase):
    def test_far_frr(self):
        cibles = [1, 1, 1, 1, 0, 0, 0, 0]
        scores = [0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.1, 0.0]
        self.assertEqual(far_frr(cibles, scores, 0.5), (0.25, 0.25))
        taux, seuil = eer(cibles, scores)
        self.assertAlmostEqual(taux, 0.25)
        self.assertEqual(far_frr(cibles, scores, seuil), (0.25, 0.25))

    def test_separation_parfaite(self):
        taux, seuil = eer([1, 1, 0, 0], [3, 2, 1, 0])
        self.assertEqual(taux, 0.0)
        self.assertEqual(far_frr([1, 1, 0, 0], [3, 2, 1, 0], seuil), (0.0, 0.0))

    def test_scores_inverses(self):
        self.assertEqual(eer([1, 1, 0, 0], [0, 1, 2, 3])[0], 1.0)


if __name__ == "__main__":
    unittest.main()
