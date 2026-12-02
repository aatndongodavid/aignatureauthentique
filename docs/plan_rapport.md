# Plan du rapport

Les chiffres et figures doivent venir de `outputs/CEDAR/`, jamais du jeu synthétique.

| Partie | Contenu | Sources | Responsable |
|---|---|---|---|
| 1. Introduction | contexte, objectif, enjeux (biométrie, deux types d'erreur) | énoncé | étudiant 5 |
| 2. Données | description de CEDAR, exemples, biais possibles | `main.py donnees`, notebook | étudiant 1 |
| 3. Prétraitement | étapes et figures avant/après | `main.py apercu` | étudiant 1 |
| 4. Caractéristiques | définition et intérêt de chaque famille | `caracteristiques.py` | étudiant 2 |
| 5. Décision | comparaison aux références, quatre modèles | `modeles.py`, `siamois.py` | étudiant 3 |
| 6. Protocole | plis par signataire, choix du seuil, mesures | `methodologie.md` | étudiant 4 |
| 7. Résultats | tableau comparatif, ROC, effet du nombre de références | `comparaison/` | étudiant 4 |
| 8. Analyse des erreurs | signataires difficiles, exemples, explications | planches et tableaux | étudiant 5 |
| 9. Conclusion | bilan, limites, pistes | `methodologie.md` | tous |

## Tableau à remplir

| Modèle | Références | FAR | FRR | EER | AUC |
|---|---|---|---|---|---|
| distance | 5 | | | | |
| logistique | 5 | | | | |
| svm | 5 | | | | |
| siamois | 5 | | | | |

## Questions auxquelles répondre

1. Quel type d'erreur coûte le plus à une banque, et quel seuil proposeriez-vous alors ?
2. Combien de références faut-il pour que le gain devienne faible ?
3. Les imitations acceptées ont-elles un point commun visible ?
4. Quelle famille de caractéristiques apporte le plus ? (la retirer et mesurer)
5. Pourquoi le seuil ne doit-il pas être choisi sur les données de test ?

## Piste non implémentée

L'étude de l'apport de chaque famille (question 4) demande une petite modification de
`GROUPES` ou de `ComparateurCaracteristiques.transformer`.
