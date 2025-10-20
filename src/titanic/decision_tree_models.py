"""
Modèles pour la Part D - Modèle mixte et arbres de décision
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class TitanicDecisionTreeClassifier:
    """
    Classificateur par Arbre de Décision pour le Titanic
    """
    
    def __init__(self, features, max_depth=None, min_samples_split=2, random_state=42):
        """
        Initialise le classificateur
        
        Args:
            features: liste des features à utiliser
            max_depth: profondeur maximale de l'arbre
            min_samples_split: nombre minimum d'échantillons pour split
            random_state: seed pour reproductibilité
        """
        self.features = features
        self.classifier = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
        self.label_encoders = {}
        self.is_fitted = False
        self.feature_names_encoded = []
        
    def prepare_data(self, df, target='Survived', handle_missing='median'):
        """
        Prépare les données pour l'entraînement/prédiction
        
        Args:
            df: DataFrame
            target: nom de la variable cible
            handle_missing: méthode pour gérer les valeurs manquantes
                          ('median', 'mean', 'drop', 'mode')
            
        Returns:
            tuple: (X, y, df_clean) ou (X, df_clean) si pas de target
        """
        df_clean = df.copy()
        
        # Gérer les valeurs manquantes pour chaque feature
        for col in self.features:
            if col in df_clean.columns:
                if df_clean[col].dtype in ['float64', 'int64']:
                    # Variables numériques
                    if handle_missing == 'median':
                        df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    elif handle_missing == 'mean':
                        df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                    elif handle_missing == 'drop':
                        df_clean = df_clean.dropna(subset=[col])
                else:
                    # Variables catégorielles
                    # Convertir en string pour éviter les problèmes de category
                    if df_clean[col].dtype.name == 'category':
                        df_clean[col] = df_clean[col].astype(str)
                    
                    if handle_missing == 'mode':
                        mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
                        df_clean[col].fillna(mode_val, inplace=True)
                    else:
                        df_clean[col].fillna('Unknown', inplace=True)
        
        X = df_clean[self.features].copy()
        
        # Encoder les variables catégorielles
        X_encoded = pd.DataFrame()
        self.feature_names_encoded = []
        
        for col in self.features:
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                if col not in self.label_encoders:
                    # Créer un nouvel encoder
                    le = LabelEncoder()
                    X_encoded[col] = le.fit_transform(X[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    # Utiliser l'encoder existant
                    le = self.label_encoders[col]
                    # Gérer les nouvelles catégories non vues
                    X_str = X[col].astype(str)
                    X_encoded[col] = X_str.apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else -1
                    )
                self.feature_names_encoded.append(col)
            else:
                X_encoded[col] = X[col]
                self.feature_names_encoded.append(col)
        
        if target in df_clean.columns:
            y = df_clean[target].copy()
            return X_encoded, y, df_clean
        else:
            return X_encoded, df_clean
    
    def fit(self, X_train, y_train):
        """
        Entraîne le classificateur
        """
        self.classifier.fit(X_train, y_train)
        self.is_fitted = True
        
    def predict(self, X_test):
        """
        Prédit les classes
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        return self.classifier.predict(X_test)
    
    def predict_proba(self, X_test):
        """
        Prédit les probabilités
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        return self.classifier.predict_proba(X_test)
    
    def plot_tree_visualization(self, max_depth_display=3, figsize=(20, 10)):
        """
        Visualise l'arbre de décision
        
        Args:
            max_depth_display: profondeur max à afficher
            figsize: taille de la figure
            
        Returns:
            matplotlib figure
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        plot_tree(
            self.classifier,
            ax=ax,
            feature_names=self.feature_names_encoded,
            class_names=['Mort', 'Survivant'],
            filled=True,
            rounded=True,
            fontsize=10,
            max_depth=max_depth_display
        )
        
        ax.set_title(f'Arbre de Décision (max_depth={max_depth_display} pour affichage)', 
                    fontsize=16, fontweight='bold')
        
        return fig
    
    def get_feature_importance(self):
        """
        Retourne l'importance des features
        
        Returns:
            DataFrame avec importance
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names_encoded,
            'Importance': self.classifier.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    
    def get_tree_info(self):
        """
        Retourne des informations sur l'arbre
        
        Returns:
            dict avec infos
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        return {
            'n_nodes': self.classifier.tree_.node_count,
            'max_depth': self.classifier.tree_.max_depth,
            'n_leaves': self.classifier.tree_.n_leaves,
            'n_features': self.classifier.n_features_in_,
            'features': self.feature_names_encoded
        }


def compare_models_performance(results_dict):
    """
    Compare les performances de plusieurs modèles
    
    Args:
        results_dict: dict avec nom_modele: {'accuracy': x, 'report': y, ...}
        
    Returns:
        DataFrame de comparaison
    """
    comparison = []
    
    for model_name, results in results_dict.items():
        comparison.append({
            'Modèle': model_name,
            'Accuracy': results['accuracy'],
            'Precision (avg)': results['classification_report']['weighted avg']['precision'],
            'Recall (avg)': results['classification_report']['weighted avg']['recall'],
            'F1-Score (avg)': results['classification_report']['weighted avg']['f1-score']
        })
    
    comparison_df = pd.DataFrame(comparison)
    comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
    
    return comparison_df


def plot_models_comparison(comparison_df, figsize=(12, 6)):
    """
    Visualise la comparaison des modèles
    
    Args:
        comparison_df: DataFrame de comparaison
        figsize: taille de la figure
        
    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Graphique 1: Accuracy
    ax = axes[0]
    comparison_df.plot(x='Modèle', y='Accuracy', kind='bar', ax=ax, 
                       color='skyblue', legend=False)
    ax.set_title('Comparaison des Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Modèle')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f')
    
    # Graphique 2: Toutes les métriques
    ax = axes[1]
    metrics_df = comparison_df.set_index('Modèle')[['Accuracy', 'Precision (avg)', 
                                                      'Recall (avg)', 'F1-Score (avg)']]
    metrics_df.plot(kind='bar', ax=ax)
    ax.set_title('Comparaison de toutes les métriques', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score')
    ax.set_xlabel('Modèle')
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    return fig


def prepare_data_with_all_features(df):
    """
    Prépare les données avec toutes les features possibles
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame préparé
    """
    df_prep = df.copy()
    
    # Gérer Embarked
    df_prep['Embarked'].fillna('Unknown', inplace=True)
    
    # Gérer Cabin - Extraire le deck (première lettre)
    df_prep['Cabin_Deck'] = df_prep['Cabin'].apply(
        lambda x: x[0] if pd.notna(x) and len(str(x)) > 0 else 'Unknown'
    )
    
    # Gérer Age
    df_prep['Age'].fillna(df_prep['Age'].median(), inplace=True)
    
    # Gérer Fare
    df_prep['Fare'].fillna(df_prep['Fare'].median(), inplace=True)
    
    # Créer FamilySize
    df_prep['FamilySize'] = df_prep['SibSp'] + df_prep['Parch'] + 1
    df_prep['IsAlone'] = (df_prep['FamilySize'] == 1).astype(int)
    
    return df_prep
