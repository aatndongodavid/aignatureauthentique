# Méthodologie

## 1. Problème

Entrées : *k* signatures authentiques de référence d'une personne et une signature à
vérifier. Sortie : un score, comparé à un seuil (accepter ou rejeter).

L'approche est **indépendante du signataire** : un seul modèle, qui apprend à comparer.
Ajouter une personne ne demande que ses références, sans réentraînement.

## 2. Prétraitement

| Étape | Pourquoi |
|---|---|
| Filtre médian 3x3 | enlever le bruit ponctuel du scan en gardant les bords |
| Seuillage d'Otsu | séparer encre et fond sans seuil réglé à la main |
| Suppression des composantes < 20 pixels | enlever les taches |
| Recadrage sur l'encre | ignorer la position dans la page |
| Redimensionnement 150 x 220 sans déformation | comparer à taille égale |

La binarisation supprime aussi le niveau de gris du fond, qui ne doit pas renseigner le
modèle. En contrepartie, on perd la pression du stylo, indice utile contre les imitations.

## 3. Caractéristiques

| Famille | Contenu | Distance |
|---|---|---|
| géométrie | allongement, densité, centre de gravité, dispersion, solidité, excentricité, inclinaison, composantes, moments de Hu | L1 moyenne sur valeurs centrées-réduites |
| profils | projections horizontale et verticale (20 bandes chacune) | L1 moyenne |
| squelette | longueur, épaisseur, extrémités, intersections | L1 moyenne sur valeurs centrées-réduites |
| HOG | orientations des contours | cosinus |
| LBP | micro-texture autour du tracé, sur une grille 2 x 4 | chi-deux |

## 4. Comparaison aux références

Pour chaque famille : distance minimale et moyenne entre la requête et les références,
brutes puis divisées par la distance moyenne **entre les références** (variabilité
naturelle de la personne). On ajoute l'écart réduit des mesures de géométrie et de
squelette. Total : 22 valeurs par comparaison.

## 5. Modèles

- **distance** : moyenne des cinq distances relatives, sans apprentissage supervisé.
- **logistique** : régression logistique sur les 22 valeurs.
- **svm** : SVM à noyau gaussien sur les mêmes valeurs.
- **siamois** : petit réseau convolutif, perte par triplets.

L'apprentissage utilise les signatures authentiques, les imitations et, pour la
régression logistique et le SVM, des signatures d'autres personnes (12 par tirage). Sans
ces dernières, le SVM acceptait plus de la moitié des signatures d'autres personnes sur
les données synthétiques de test.

## 6. Évaluation

- Validation croisée en 5 plis **de signataires** : 44 pour l'entraînement, 11 pour le test.
- Seuil : celui de l'EER, mesuré par validation croisée interne (4 plis) sur les 44
  signataires d'entraînement. Le test n'intervient pas dans son choix.
- 3 tirages des références par signataire, graine fixe.
- Mesures principales sur les imitations volontaires ; le FAR face aux signatures
  d'autres personnes est donné à part (`FAR_aleatoires`).

| Mesure | Sens |
|---|---|
| FAR, FRR | taux d'erreur **au seuil choisi à l'avance** : ce qu'obtiendrait un utilisateur |
| EER, AUC | pouvoir de séparation, indépendamment du seuil choisi |
| EER moyen et écart-type par pli | stabilité selon les signataires testés |

L'EER est calculé sur le test : c'est un résumé de la courbe, pas un réglage utilisable.
Les scores de chaque pli sont recentrés sur son seuil avant d'être regroupés.

## 7. Analyse des erreurs

`erreurs_par_signataire.csv` classe les personnes par difficulté ;
`correlations_erreur.csv` relie l'EER à la variabilité, à la densité d'encre et à
l'allongement (corrélation de rang). Les planches montrent les erreurs les plus franches.
Une corrélation n'établit pas une cause : vérifier sur les images.

## 8. Limites

- Les résultats valent pour CEDAR (scans propres, imitateurs et conditions du jeu), pas
  pour des chèques ou formulaires réels.
- Avec 11 signataires par pli, comparer des écarts faibles entre modèles demande prudence.
- Les réglages (taille d'image, familles, paramètres) n'ont pas été optimisés. Toute
  optimisation doit se faire sur les seuls signataires d'entraînement.
