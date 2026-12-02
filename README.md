# Vérification de signatures manuscrites (Thème 5, groupe G5)

À partir de quelques signatures de référence d'une personne, le système décide si une
nouvelle signature est authentique ou imitée.

## Installation

Environnement existant : `C:\dev\envs\ml`. Dans PowerShell, depuis ce dossier :

    C:\dev\envs\ml\Scripts\Activate.ps1

Sur une autre machine : `pip install -r requirements.txt`.

## Données

Placer le jeu public CEDAR dans `data/raw/CEDAR/`. L'arborescence est libre, seuls les
noms comptent : `original_<signataire>_<numéro>.png` et `forgeries_<signataire>_<numéro>.png`.
Aucune signature réelle ne doit être collectée.

## Utilisation

    python main.py donnees
    python main.py evaluer --modele svm
    python main.py comparer
    python main.py entrainer --modele svm
    python main.py verifier --systeme outputs/modeles/CEDAR_svm.joblib --references a.png b.png c.png --requete q.png
    python main.py apercu chemin/image.png

Sans CEDAR, pour essayer le code (résultats sans valeur scientifique) :

    python main.py synthetique
    python main.py evaluer --data data/synthetique --modele svm

Réseau siamois (optionnel) :
`python main.py evaluer --modele siamois --epoques 5 --plis-internes 2`

Sans carte graphique il est lent : environ 7 minutes sur le petit jeu synthétique avec
2 époques. Sur CEDAR, prévoir plusieurs heures.

Pas à pas : ouvrir `notebooks/01_exploration.ipynb` avec le noyau de `C:\dev\envs\ml`.

Documents : [méthodologie](docs/methodologie.md), [plan du rapport](docs/plan_rapport.md).

Tests : `python -m unittest discover -s tests -t .`

## Architecture

| Fichier | Rôle |
|---|---|
| `main.py` | commandes |
| `verifsig/config.py` | paramètres |
| `verifsig/donnees.py` | lecture de CEDAR |
| `verifsig/pretraitement.py` | filtre médian, Otsu, nettoyage, recadrage, normalisation |
| `verifsig/caracteristiques.py` | géométrie, profils, squelette, HOG, LBP |
| `verifsig/protocole.py` | plis par signataire, tirage des références |
| `verifsig/modeles.py` | distance, régression logistique, SVM |
| `verifsig/siamois.py` | réseau siamois (PyTorch) |
| `verifsig/evaluation.py` | FAR, FRR, EER, ROC, validation croisée |
| `verifsig/analyse.py` | analyse des erreurs |
| `verifsig/figures.py` | figures |
| `verifsig/systeme.py` | système final |
| `verifsig/synthetique.py` | données de test |

## Protocole

- 5 plis séparés par signataire : chacun est testé une fois, par un modèle qui ne l'a pas vu.
- Seuil choisi par validation croisée interne sur les seuls signataires d'entraînement.
- 5 références par défaut, 3 tirages ; une référence n'est jamais testée.
- L'entraînement inclut des signatures d'autres personnes (logistique et SVM).
- La ROC et l'EER regroupés utilisent les scores recentrés sur le seuil de chaque pli.

## Résultats

Dans `outputs/<jeu>/...` : `mesures.json`, `roc.png`, `far_frr.png`, `distributions.png`,
`erreurs_par_signataire.csv`, `fausses_acceptations.png`, `faux_rejets.png`.

## Répartition proposée (5 étudiants)

1. Données et prétraitement
2. Caractéristiques
3. Modèles de décision
4. Évaluation, ROC et EER
5. Analyse des erreurs, démonstration et rapport
