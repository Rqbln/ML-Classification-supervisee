"""
Modèles ML pour la Part II - Risque Cardiaque
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def split_heart_disease_data(df, target='target', test_size=0.2, random_state=42):
    """
    Sépare les données en train/test
    
    Args:
        df: DataFrame
        target: colonne cible
        test_size: proportion du test set
        random_state: seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, train_df, test_df)
    """
    # Séparer features et target
    X = df.drop(columns=[target])
    y = df[target]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Recréer les DataFrames complets
    train_df = X_train.copy()
    train_df[target] = y_train
    
    test_df = X_test.copy()
    test_df[target] = y_test
    
    return X_train, X_test, y_train, y_test, train_df, test_df


class HeartDiseaseNaiveBayesClassifier:
    """
    Classificateur Naive Bayes pour les maladies cardiaques
    """
    
    def __init__(self, categorical_features, use_gaussian=False):
        """
        Initialise le classificateur
        
        Args:
            categorical_features: liste des features catégorielles à encoder
            use_gaussian: utiliser GaussianNB au lieu de CategoricalNB
        """
        self.categorical_features = categorical_features
        self.use_gaussian = use_gaussian
        self.classifier = GaussianNB() if use_gaussian else CategoricalNB()
        self.is_fitted = False
        self.feature_names = None
        
    def prepare_data(self, df, target='target'):
        """
        Prépare les données avec encodage one-hot
        
        Args:
            df: DataFrame
            target: colonne cible
            
        Returns:
            tuple: (X, y) ou X seulement
        """
        df_prep = df.copy()
        
        # One-hot encoding des variables catégorielles
        X = pd.get_dummies(df_prep[self.categorical_features], drop_first=True)
        self.feature_names = X.columns.tolist()
        
        if target in df_prep.columns:
            y = df_prep[target]
            return X, y
        else:
            return X
    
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
    
    def evaluate(self, X_test, y_test):
        """
        Évalue le modèle
        
        Returns:
            dict avec métriques
        """
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, 
                                       target_names=['Pas de maladie', 'Maladie'],
                                       output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
    
    def get_class_priors(self):
        """
        Retourne les probabilités a priori des classes
        
        Returns:
            array: probabilités a priori
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        # Pour CategoricalNB et GaussianNB
        if hasattr(self.classifier, 'class_prior_'):
            return self.classifier.class_prior_
        elif hasattr(self.classifier, 'class_log_prior_'):
            return np.exp(self.classifier.class_log_prior_)
        else:
            raise AttributeError("Le classificateur n'a pas d'attribut class_prior_")


class HeartDiseaseDecisionTreeClassifier:
    """
    Classificateur par Arbre de Décision pour les maladies cardiaques
    """
    
    def __init__(self, numerical_features, categorical_features, 
                 max_depth=None, min_samples_split=2, random_state=42):
        """
        Initialise le classificateur
        
        Args:
            numerical_features: liste des features numériques à normaliser
            categorical_features: liste des features catégorielles à encoder
            max_depth: profondeur max de l'arbre
            min_samples_split: min échantillons pour split
            random_state: seed
        """
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.classifier = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names = None
        
    def prepare_data(self, df, target='target', fit_scaler=False):
        """
        Prépare les données avec normalisation et encodage
        
        Args:
            df: DataFrame
            target: colonne cible
            fit_scaler: ajuster le scaler (True pour train, False pour test)
            
        Returns:
            tuple: (X, y) ou X seulement
        """
        df_prep = df.copy()
        
        # Normaliser les variables numériques
        if fit_scaler:
            numerical_normalized = pd.DataFrame(
                self.scaler.fit_transform(df_prep[self.numerical_features]),
                columns=self.numerical_features,
                index=df_prep.index
            )
        else:
            numerical_normalized = pd.DataFrame(
                self.scaler.transform(df_prep[self.numerical_features]),
                columns=self.numerical_features,
                index=df_prep.index
            )
        
        # One-hot encoding des catégorielles
        categorical_encoded = pd.get_dummies(
            df_prep[self.categorical_features], 
            drop_first=True
        )
        
        # Combiner
        X = pd.concat([numerical_normalized, categorical_encoded], axis=1)
        self.feature_names = X.columns.tolist()
        
        if target in df_prep.columns:
            y = df_prep[target]
            return X, y
        else:
            return X
    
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
    
    def evaluate(self, X_test, y_test):
        """
        Évalue le modèle
        
        Returns:
            dict avec métriques
        """
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, 
                                       target_names=['Pas de maladie', 'Maladie'],
                                       output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
    
    def plot_tree_visualization(self, max_depth_display=3, figsize=(20, 10)):
        """
        Visualise l'arbre de décision
        
        Returns:
            matplotlib figure
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        plot_tree(
            self.classifier,
            ax=ax,
            feature_names=self.feature_names,
            class_names=['Pas de maladie', 'Maladie'],
            filled=True,
            rounded=True,
            fontsize=9,
            max_depth=max_depth_display
        )
        
        ax.set_title(f'Arbre de Décision - Prédiction Maladie Cardiaque\n(Profondeur affichée: {max_depth_display})', 
                    fontsize=16, fontweight='bold')
        
        return fig
    
    def get_feature_importance(self):
        """
        Retourne l'importance des features
        
        Returns:
            DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.classifier.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    
    def get_tree_info(self):
        """
        Informations sur l'arbre
        
        Returns:
            dict
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        return {
            'n_nodes': self.classifier.tree_.node_count,
            'max_depth': self.classifier.tree_.max_depth,
            'n_leaves': self.classifier.tree_.n_leaves,
            'n_features': self.classifier.n_features_in_
        }
    
    def visualize_tree(self, max_depth=3):
        """
        Visualise l'arbre de décision
        
        Args:
            max_depth: profondeur maximale à afficher
            
        Returns:
            matplotlib figure
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné")
        
        from sklearn.tree import plot_tree
        
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(
            self.classifier,
            max_depth=max_depth,
            feature_names=self.feature_names,
            class_names=['Pas de maladie', 'Maladie'],
            filled=True,
            ax=ax,
            fontsize=10
        )
        ax.set_title(f'Arbre de Décision (profondeur max visualisée: {max_depth})')
        plt.tight_layout()
        return fig


def visualize_evaluation_results(results, model_name="Modèle"):
    """
    Visualise les résultats d'évaluation
    
    Args:
        results: dict retourné par evaluate()
        model_name: nom du modèle
        
    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Matrice de confusion
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
               xticklabels=['Pas de maladie', 'Maladie'],
               yticklabels=['Pas de maladie', 'Maladie'])
    axes[0].set_ylabel('Vraie classe')
    axes[0].set_xlabel('Classe prédite')
    axes[0].set_title(f'Matrice de Confusion - {model_name}\nAccuracy: {results["accuracy"]:.4f}')
    
    # Métriques par classe
    report_df = pd.DataFrame(results['classification_report']).transpose()
    metrics_to_plot = report_df.loc[['Pas de maladie', 'Maladie'], 
                                     ['precision', 'recall', 'f1-score']]
    
    x = np.arange(len(metrics_to_plot.index))
    width = 0.25
    
    axes[1].bar(x - width, metrics_to_plot['precision'], width, 
               label='Precision', color='skyblue')
    axes[1].bar(x, metrics_to_plot['recall'], width, 
               label='Recall', color='lightcoral')
    axes[1].bar(x + width, metrics_to_plot['f1-score'], width, 
               label='F1-Score', color='lightgreen')
    
    axes[1].set_ylabel('Score')
    axes[1].set_title(f'Métriques par Classe - {model_name}')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_to_plot.index)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1.1])
    
    plt.tight_layout()
    return fig
