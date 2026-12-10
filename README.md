# TP 1 — Perceptron de Rosenblatt

## Présentation

Ce TP porte sur le perceptron de Rosenblatt, un modèle de classification binaire. Le but est de programmer le modèle avec NumPy, de tester son apprentissage et d'étudier ses limites.

## Contenu du TP

| Exercice | Sujet |
| --- | --- |
| 1 | Représentation du perceptron et prédiction |
| 2 | Calcul des erreurs, de l'accuracy et du coût |
| 3 | Apprentissage et frontière de décision |
| 4 | Influence du taux d'apprentissage et de l'initialisation |
| 5 | Normalisation des données |
| 6 | Portes logiques, XOR et réseau multicouche |
| 7 | Comparaison avec scikit-learn (optionnel) |

## Organisation du dépôt

Structure prévue (les captures restent à ajouter) :

```text
.
├── TP_Perceptron_Rosenblatt.ipynb
├── README.md
├── RAPPORT.md
├── figures/
│   ├── ex3_erreurs_et_frontiere.png
│   └── ex4_donnees_2d.png
└── captures/
```

Le notebook contient le code et les résultats. Le [rapport](RAPPORT.md) présente les réponses et l'analyse des expériences. Le dossier `figures` contient les graphiques produits par le notebook et `captures` doit contenir les captures des exécutions réelles.

## Installation et exécution

Python 3 et les bibliothèques NumPy, Matplotlib et scikit-learn sont nécessaires. Pour ouvrir le notebook avec JupyterLab :

```bash
python -m pip install numpy matplotlib scikit-learn jupyterlab
```

Créer le dossier `figures` à la racine du dépôt avant l'exécution (le notebook y enregistre deux graphiques).

```bash
python -c "from pathlib import Path; Path('figures').mkdir(exist_ok=True)"
jupyter lab
```

Ouvrir `TP_Perceptron_Rosenblatt.ipynb` et exécuter les cellules dans l'ordre avec **Restart Kernel and Run All Cells**.


## Mots-clés

#MachineLearning #DeepLearning #Perceptron #Python #DataScience #NumPy #ScikitLearn

Topics GitHub proposés : `machine-learning`, `deep-learning`, `perceptron`, `python`, `data-science`, `numpy`, `scikit-learn`.
