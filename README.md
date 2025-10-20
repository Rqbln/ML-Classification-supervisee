# 🧠 TP3 – Classification Supervisée

### *Machine Learning I – ECE Paris S7*

**Date : 20 octobre 2025**

---

## 📖 Description

Ce projet implémente une **application Streamlit** permettant d’analyser deux datasets de classification supervisée et de prédire des résultats à l’aide d’algorithmes de Machine Learning :

* 🚢 **Titanic** : Prédiction de la survie des passagers
* ❤️ **Heart Disease UCI** : Prédiction du risque de maladie cardiaque

---

## 📁 Structure du projet

```
TP3/
├── app.py                      # Application Streamlit principale
├── requirements.txt            # Dépendances Python
├── README.md                   # Ce fichier
├── TP3.pdf                     # Énoncé du TP
│
├── data/                       # Datasets
│   ├── titanic_train.csv
│   ├── titanic_test.csv
│   └── heart-disease-UCI.csv
│
├── src/                        # Code source modulaire
│   ├── titanic/
│   │   ├── utils.py
│   │   ├── analysis.py
│   │   ├── analysis_part_c.py
│   │   ├── data_processing.py
│   │   ├── naive_bayes.py
│   │   └── decision_tree_models.py
│   │
│   └── heart_disease/
│       ├── analysis.py
│       └── models.py
│
└── docs/                       # Documentation additionnelle
```

---

## 🚀 Installation

### 1. Prérequis

* Python ≥ 3.8
* `pip` installé

### 2. Installation rapide

```bash
git clone <repo>
cd TP3
pip install -r requirements.txt
```

### 3. (Optionnel) Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

---

## ▶️ Lancement de l’application

```bash
streamlit run app.py
```

L’application s’ouvrira automatiquement dans votre navigateur à l’adresse :
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🧩 Technologies utilisées

| Catégorie            | Librairies                                                                               |
| -------------------- | ---------------------------------------------------------------------------------------- |
| **Core**             | Python 3.13, Streamlit                                                                   |
| **Data Science**     | Pandas, NumPy, Matplotlib, Seaborn                                                       |
| **Machine Learning** | Scikit-learn (`CategoricalNB`, `GaussianNB`, `DecisionTreeClassifier`, `StandardScaler`) |
| **Statistiques**     | SciPy (test du Chi²)                                                                     |

---

## 🧠 Fonctionnalités principales

* Analyse exploratoire des données (EDA)
* Visualisations dynamiques
* Prétraitement et encodage des features
* Modélisation (Naive Bayes, Decision Trees)
* Évaluation : Accuracy, F1-Score, Matrice de confusion
* Export des résultats CSV
* Interface Streamlit intuitive et interactive

---

## 🚢 Part I – Dataset Titanic

### 🎯 Objectif

Prédire la **survie des passagers** en fonction de leurs caractéristiques (âge, sexe, classe, etc.).

### 📊 Résumé du dataset

* **Source** : [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
* **Taille** : 891 passagers (train) / 418 (test)
* **Variables** : 12 colonnes
* **Taux de survie** : ~38%

### 📈 Résultats comparatifs

| Modèle               | Accuracy   | F1-Score |
| -------------------- | ---------- | -------- |
| NB: Child + Sex      | 78.47%     | 0.71     |
| NB: Pclass + Fare2   | 66.97%     | 0.61     |
| NB: Toutes variables | 81.34%     | 0.75     |
| DT: Basique          | 82.30%     | 0.76     |
| **DT: Avancé** 🏆    | **83.73%** | **0.79** |

**Features importantes :**

1. Sex (0.35)
2. Fare (0.22)
3. Age (0.18)
4. Pclass (0.15)

---

## ❤️ Part II – Dataset Heart Disease UCI

### 🎯 Objectif

Prédire le **risque de maladie cardiaque** à partir de 14 variables médicales.

### 📊 Résumé du dataset

* **Source** : UCI Machine Learning Repository
* **Taille** : 303 patients
* **Équilibre** : 45.5% sains / 54.5% malades

### 📈 Résultats comparatifs

| Modèle                     | Accuracy   | F1-Score |
| -------------------------- | ---------- | -------- |
| NB: Sex + Age + Chol       | 78.69%     | 0.81     |
| **DT: Toutes features** 🏆 | **83.61%** | **0.86** |

**Features importantes :**

1. `ca` (nombre de vaisseaux) – 0.28
2. `cp` (type douleur thoracique) – 0.19
3. `thalach` (fréquence cardiaque max) – 0.15
4. `oldpeak` – 0.12
5. `thal` – 0.10

---

## 🎓 Concepts clés

### 1. Prétraitement

* Imputation valeurs manquantes
* Encodage catégoriel (one-hot)
* Normalisation (`StandardScaler`)
* Feature engineering (FamilySize, IsAlone, etc.)

### 2. Analyse exploratoire

* Distributions, corrélations
* Tests d’indépendance (Chi²)
* Heatmaps, barplots, pairplots

### 3. Algorithmes

* **Naive Bayes** : indépendance conditionnelle
* **Decision Tree** : partition récursive, critère de Gini, importance des features

### 4. Évaluation

* Accuracy, Precision, Recall, F1
* Matrice de confusion
* Validation train/test stratifiée

---

## 📊 Résultats finaux

| Dataset          | Meilleur modèle       | Accuracy   | Feature clé         |
| ---------------- | --------------------- | ---------- | ------------------- |
| 🚢 Titanic       | Decision Tree avancé  | **83.73%** | Sexe                |
| ❤️ Heart Disease | Decision Tree complet | **83.61%** | Nombre de vaisseaux |

**Insights globaux :**

* Decision Tree > Naive Bayes sur les deux datasets
* Feature engineering = gain de performance
* Dataset équilibré facilite l’apprentissage
* Visualisations → meilleure interprétation

---

## 🔧 Améliorations futures

### Court terme

* Validation croisée (k-fold)
* GridSearchCV pour hyperparamètres
* Ajout Random Forest / XGBoost
* Courbes ROC et AUC

### Moyen terme

* Feature engineering avancé
* Ensemble methods / stacking
* Interprétabilité (SHAP)
* Sauvegarde automatique des modèles

### Long terme

* API REST de prédiction
* Dashboard de monitoring
* Déploiement Docker / Cloud

---

## 👥 Auteur

**TP3 – Machine Learning I – ECE Paris S7**
👨‍🏫 *Encadrant :* **Issam Falih**
📅 *Année :* 2025

---

## 📄 Licence

Projet à usage **pédagogique** – ECE Paris

---

## 🆘 Support

En cas de problème :

1. ✅ Vérifiez les dépendances (`pip install -r requirements.txt`)
2. ✅ Placez les fichiers CSV dans le dossier `data/`
3. ✅ Assurez-vous d’utiliser Python ≥ 3.8
4. ✅ Consultez les logs Streamlit en cas d’erreur

---

## ⚡ Quick Start

```bash
git clone https://github.com/Rqbln/ML-Classification-supervisee.git
cd ML-Classification-supervisee
pip install -r requirements.txt
streamlit run app.py
```

---

## 🌐 Déploiement sur Streamlit Cloud

Cette application peut être déployée sur Streamlit Cloud pour un accès public.

### Comment déployer:

1. **Push** ce repository sur GitHub
2. Connectez-vous sur [share.streamlit.io](https://share.streamlit.io)
3. Cliquez sur "New app"
4. Sélectionnez votre repository: `Rqbln/ML-Classification-supervisee`
5. Branch: `main` (ou `master`)
6. Main file path: `app.py`
7. Cliquez sur "Deploy"

L'application sera accessible via une URL du type: `https://ml-classification-supervisee.streamlit.app`