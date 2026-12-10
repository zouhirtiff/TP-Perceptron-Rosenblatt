# Rapport du TP 1 — Perceptron de Frank Rosenblatt

**Réalisé par :** ZOUHIR OURIHA

## Introduction

L'objectif de ce TP est de comprendre le fonctionnement du perceptron pour la classification binaire. Le travail commence par le calcul des prédictions, puis passe à l'apprentissage des poids. Les expériences suivantes permettent d'étudier le taux d'apprentissage, la normalisation et le problème XOR.

Les résultats ci-dessous correspondent aux sorties enregistrées dans le notebook. Les tests portent sur les données d'entraînement.

## Exercice 1 — Représentation du modèle du perceptron

Les données du TD1 contiennent quatre exemples avec trois caractéristiques. Les classes sont +1 et -1. La fonction `add_bias` ajoute une colonne de 1 au début de la matrice. La taille de la matrice passe donc de (4, 3) à (4, 4).

La fonction `activation_signe` renvoie +1 si le potentiel d'activation est positif ou nul, et -1 sinon. La prédiction est calculée d'abord avec une boucle puis avec `np.dot`.

**Résultats :**

- Premier exemple : classe prédite +1.
- Prédictions sur les quatre exemples : `[1, 1, -1, -1]`.
- Étiquettes réelles : `[1, 1, -1, -1]`.

**Réponse :** La fonction `predict` permet de traiter les quatre exemples en une seule opération. La fonction `predict_one_example_loop` est prévue pour un seul exemple. Pour traiter toute la matrice avec cette fonction, il faudrait parcourir ses lignes.

## Exercice 2 — Mesure de l'erreur et taux d'exactitude

La fonction `compute_errors_loop` compte les erreurs avec une boucle. La fonction `compute_metrics` calcule le nombre d'erreurs, l'accuracy et le coût de Rosenblatt avec NumPy.

| Poids | Erreurs | Accuracy | Coût |
| --- | ---: | ---: | ---: |
| `w_init` | 0 | 1,0 | 0,0 |
| Poids nuls | 2 | 0,5 | 0,0 |

Avec les poids nuls, le potentiel vaut zéro pour chaque exemple. La fonction d'activation retourne donc toujours +1, ce qui explique les deux erreurs. Le coût reste nul car tous les produits entre étiquette et potentiel sont nuls. Un coût nul ne signifie donc pas ici que toutes les prédictions sont correctes.

## Exercice 3 — Algorithme d'apprentissage

La fonction `train_perceptron` parcourt les exemples à chaque époque. En cas d'erreur, elle corrige les poids selon la règle suivante :

$$w \leftarrow w + \eta(y-\hat{y})x$$

L'apprentissage s'arrête lorsqu'une époque se termine sans erreur ou lorsque le nombre maximal d'époques est atteint.

Pour les données du TD1, les poids sont initialisés à zéro et le taux d'apprentissage vaut 0,2.

| Indicateur | Résultat |
| --- | --- |
| Époque de convergence | 15 |
| Poids finaux | `[-2.4, -1.2, 0.0, 1.6]` |
| Prédictions | `[1, 1, -1, -1]` |

La courbe des erreurs montre que le nombre d'erreurs n'est pas strictement décroissant à chaque époque. À la 15e époque, il atteint zéro. La droite séparatrice dans le plan (x1, x3) est donnée par `x3 = 1.5 + 0.75*x1`.

Graphique produit : `figures/ex3_erreurs_et_frontiere.png`.

## Exercice 4 — Taux d'apprentissage et initialisation

Le jeu de données contient 60 exemples en deux dimensions. Trois taux d'apprentissage sont testés avec une initialisation nulle (A), puis avec les poids `[3, -5, 5]` (B).

| Eta | Époques A | Mises à jour A | Époques B | Mises à jour B |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 1 | 3 | 5 |
| 0,1 | 2 | 1 | 13 | 29 |
| 0,001 | 2 | 1 | 1166 | 2863 |

**Réponse :** Dans l'expérience A, le nombre d'époques reste égal à deux. Lorsque les poids de départ sont nuls, changer le taux d'apprentissage positif revient à multiplier les poids par un facteur positif, ce qui ne change pas le signe des prédictions en arithmétique exacte. Dans l'expérience B, un taux faible rend les corrections plus lentes. Pour eta = 0,001, il faut 1166 époques pour converger.

Graphique du jeu de données : `figures/ex4_donnees_2d.png`.

## Exercice 5 — Normalisation des caractéristiques

Le jeu de données immobilières contient 60 exemples décrits par la surface et le nombre de chambres. Ces deux caractéristiques ont des échelles différentes. La fonction `zscore_normalize_features` soustrait la moyenne et divise par l'écart type de chaque colonne. Le biais est ajouté après cette opération.

Les deux entraînements utilisent eta = 0,1, des poids nuls et un maximum de 5 000 époques.

| Indicateur | Données brutes | Données normalisées |
| --- | ---: | ---: |
| Époques | 5000 | 4 |
| Erreurs à la dernière époque | 28 | 0 |
| Mises à jour | 127793 | 17 |
| Poids finaux (arrondis) | `[-5513, 99.53, 1414.4]` | `[0.2, 0.79, 0.68]` |

**Réponse :** La normalisation améliore fortement la convergence dans cette expérience. Le théorème de Novikoff borne le nombre de mises à jour par $(R/\gamma)^2$ pour des données linéairement séparables, où R est le rayon des données et gamma la marge géométrique. La standardisation réduit ici le déséquilibre des échelles. Elle peut modifier à la fois R et la marge ; le rapport exact n'a pas été calculé dans le notebook. Les résultats expérimentaux montrent néanmoins une nette amélioration.

## Exercice 6 — Limites du perceptron

### 6.1 Portes logiques ET, OU et XOR

| Porte | Époques | Convergence | Prédictions |
| --- | ---: | --- | --- |
| ET | 4 | Oui | `[-1, -1, -1, 1]` |
| OU | 4 | Oui | `[-1, 1, 1, 1]` |
| XOR | 50 | Non | `[1, 1, -1, -1]` |

**Réponse :** ET et OU sont linéairement séparables. XOR ne peut pas être séparé par une seule droite, ce qui explique l'absence de convergence du perceptron simple.

### 6.2 Feature Engineering

Une nouvelle caractéristique `x3 = x1*x2` est ajoutée aux données. Le perceptron converge à la 8e époque avec les poids `[-0.4, 0.4, 0.4, -1.2]`. Les prédictions `[-1, 1, 1, -1]` correspondent aux étiquettes de XOR.

### 6.3 Réseau multicouche

La couche cachée contient deux neurones qui calculent OU et ET. Le neurone de sortie combine les résultats pour obtenir XOR : OU ET NON(ET). Les poids sont fixés à partir du TD1, et non appris dans cette partie.

Les sorties obtenues sont `[0, 1, 1, 0]`, ce qui correspond à la table de vérité de XOR avec la convention 0/1.

## Exercice 7 — Utilisation de scikit-learn

Les données immobilières sont standardisées avec `StandardScaler`. Le modèle `Perceptron` est ensuite entraîné avec scikit-learn.

| Implémentation | Accuracy | Biais | Poids |
| --- | ---: | ---: | --- |
| scikit-learn | 1,0 | 0,2 | `[0.85, 0.74]` |
| NumPy | 1,0 | 0,2 | `[0.79, 0.68]` |

Les deux modèles classent correctement les données d'entraînement. Les poids sont différents, ce qui est possible car plusieurs frontières peuvent séparer les mêmes données. Les taux d'apprentissage utilisés diffèrent également (0,2 pour scikit-learn, 0,1 pour l'implémentation NumPy de l'exercice 5). L'expérience ne mesure pas les performances sur des données de test indépendantes.

## Conclusion

Ce TP montre comment un perceptron apprend en corrigeant ses poids après une erreur. Les expériences mettent en évidence l'influence de l'initialisation et des échelles des caractéristiques. Le cas XOR montre la limite du modèle linéaire et l'intérêt d'ajouter des caractéristiques ou d'utiliser plusieurs neurones.
