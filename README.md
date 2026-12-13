# Réseaux de neurones artificiels : ANN et MLP sur le dataset Iris

Devoir individuel — Filière IDIA — Encadrant : Prof. Mostafa EZZIYYANI
Auteur : **OUARAGHOUANE Nour El Houda**

Étude expérimentale d'un ANN sans couche cachée puis de perceptrons multicouches (MLP) pour classer les trois espèces d'Iris. L'objectif est de comprendre les mécanismes d'apprentissage (activations, initialisation, learning rate, batch size, architecture, sur-apprentissage) et pas seulement d'obtenir un score.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `TP_ANN_MLP_Iris_ScikitLearn.ipynb` | Notebook complet, commenté et exécutable |
| `Rapport_ANN_MLP_Iris.pdf` | Rapport |
| `Presentation_ANN_MLP_Iris.pptx` | Présentation  |
| `requirements.txt` | Dépendances Python (voir plus bas) |

## Jeu de données

- **Iris** (R. A. Fisher, 1936), chargé avec `sklearn.datasets.load_iris` (aucun fichier à télécharger). Également disponible sur [UCI](https://archive.ics.uci.edu/dataset/53/iris).
- 150 observations, 4 features (longueur et largeur des sépales et des pétales, en cm), target : espèce (setosa, versicolor, virginica).
- Classes équilibrées (50 / 50 / 50), aucune valeur manquante, une ligne dupliquée conservée.

## Protocole

- Séparation stratifiée : **105 train / 22 validation / 23 test** (70 / 15 / 15 %).
- Standardisation (`StandardScaler`) ajustée uniquement sur le train.
- Graine fixée : `random_state = 42`.
- Le jeu de validation sert à comparer les configurations, le jeu de test à l'évaluation finale.

## Contenu du notebook

| Partie | Contenu |
|---|---|
| **A** | ANN sans couche cachée (4 entrées → 3 sorties, softmax, 15 paramètres) |
| **B** | Comparaison de 5 activations : Sigmoid, Tanh, ReLU, Leaky ReLU, ELU (MLP implémenté en NumPy) |
| **C** | Initialisation (Zero, Random, Xavier, He), learning rate, batch size |
| **D** | MLP : profondeur, nombre de neurones, Identity contre ReLU, frontières de décision (PCA) |
| **E** | Sous-apprentissage, bon ajustement, sur-apprentissage |
| **F** | Métriques, matrice de confusion, courbes ROC du modèle final |

## Résultats principaux

| Expérience | Résultat |
|---|---|
| ANN sans couche cachée | 95,65 % d'Accuracy sur le test (22 / 23) |
| Activations (test) | ReLU et Leaky ReLU : 100 % · Tanh et ELU : 95,65 % · Sigmoid : 91,30 % |
| Initialisation | Zero : aucun apprentissage (perte bloquée à ln 3 = 1,0986) · Xavier : convergence la plus rapide |
| Learning rate | 0,01 : bon compromis · 0,1 : Loss de validation minimale vers l'époque 84, puis sur-apprentissage |
| Architecture | MLP à 1 couche (8 neurones) : meilleur compromis (Loss de validation 0,161, 67 paramètres) |
| Sur-apprentissage | Loss de validation de 0,14 à 0,88 alors que l'Accuracy reste à 90,91 % |
| MLP final (8 neurones, ReLU) | 100 % sur le test, AUC = 1,0 pour chaque classe |

**Limites :** les jeux de validation (22) et de test (23) sont petits, donc une seule fleur change l'Accuracy d'environ 4 points. Chaque expérience utilise une seule graine, et ReLU a été choisi en regardant le jeu de test (partie B). Les optimiseurs (SGD, RMSprop), Dropout et L1 n'ont pas été comparés.

## Installation et exécution

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/<nom-du-depot>.git
cd <nom-du-depot>

# 2. (Recommandé) créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer le notebook
jupyter notebook TP_ANN_MLP_Iris_ScikitLearn.ipynb
```

Puis exécuter toutes les cellules dans l'ordre (*Run All*). L'exécution complète dure environ une minute sur un ordinateur portable standard. Les durées d'entraînement peuvent varier selon la machine.

### `requirements.txt`

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

## Reproductibilité

Toutes les expériences utilisent la graine `42`. Les valeurs peuvent légèrement varier avec une autre version de Scikit-learn ou de NumPy.

## Références

- Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems.* Annals of Eugenics, 7(2).
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12.
- Glorot, X. et Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.
- He, K. et al. (2015). *Delving deep into rectifiers.* ICCV.
