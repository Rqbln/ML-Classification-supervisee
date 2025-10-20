"""
Classification Naive Bayes pour le TP3
Questions 5, 6, 7
"""

import pandas as pd
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class TitanicNaiveBayesClassifier:
    """
    Classificateur Naive Bayes pour prédire la survie sur le Titanic
    """
    
    def __init__(self, features=['Child', 'Sex']):
        """
        Initialise le classificateur
        
        Args:
            features: liste des features à utiliser
        """
        self.features = features
        self.classifier = CategoricalNB()
        self.label_encoders = {}
        self.is_fitted = False
        
    def prepare_data(self, df, target='Survived'):
        """
        Prépare les données pour l'entraînement/prédiction
        
        Args:
            df: DataFrame
            target: nom de la variable cible
            
        Returns:
            tuple: (X, y) ou X seulement si target absent
        """
        # Filtrer les valeurs manquantes dans les features
        df_clean = df.dropna(subset=self.features)
        
        X = df_clean[self.features].copy()
        
        # Encoder les variables catégorielles
        X_encoded = pd.DataFrame()
        for col in self.features:
            if col not in self.label_encoders:
                # Créer un nouvel encoder pour l'entraînement
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                # Utiliser l'encoder existant pour la prédiction
                le = self.label_encoders[col]
                X_encoded[col] = le.transform(X[col].astype(str))
        
        if target in df_clean.columns:
            y = df_clean[target].copy()
            return X_encoded, y, df_clean
        else:
            return X_encoded, df_clean
    
    def fit(self, X_train, y_train):
        """
        Entraîne le classificateur
        
        Args:
            X_train: features d'entraînement
            y_train: target d'entraînement
        """
        self.classifier.fit(X_train, y_train)
        self.is_fitted = True
        
    def predict(self, X_test):
        """
        Prédit les classes
        
        Args:
            X_test: features de test
            
        Returns:
            array de prédictions
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné avant de faire des prédictions")
        return self.classifier.predict(X_test)
    
    def predict_proba(self, X_test):
        """
        Prédit les probabilités de classe
        
        Args:
            X_test: features de test
            
        Returns:
            array de probabilités
        """
        if not self.is_fitted:
            raise ValueError("Le classificateur doit être entraîné avant de faire des prédictions")
        return self.classifier.predict_proba(X_test)
    
    def get_model_info(self):
        """
        Retourne les informations sur le modèle entraîné
        
        Returns:
            dict avec les informations du modèle
        """
        if not self.is_fitted:
            return {"error": "Le modèle n'a pas encore été entraîné"}
        
        # Calculer les probabilités a priori à partir des log probabilités
        class_prior = np.exp(self.classifier.class_log_prior_)
        
        info = {
            'class_prior': class_prior,
            'class_log_prior': self.classifier.class_log_prior_,
            'classes': self.classifier.classes_,
            'category_count': self.classifier.category_count_,
            'n_features': self.classifier.n_features_in_,
            'feature_names': self.features
        }
        
        return info
    
    def describe_model(self):
        """
        Description détaillée du modèle
        
        Returns:
            str: description formatée
        """
        if not self.is_fitted:
            return "Le modèle n'a pas encore été entraîné"
        
        info = self.get_model_info()
        
        description = f"""
        **Description du Classificateur Naive Bayes:**
        
        **1. Classes prédites:**
        - Classes: {info['classes']} (0 = Mort, 1 = Survivant)
        
        **2. Probabilités a priori (class_prior_):**
        - P(Mort) = {info['class_prior'][0]:.4f}
        - P(Survivant) = {info['class_prior'][1]:.4f}
        
        Ces probabilités représentent la proportion de chaque classe dans les données 
        d'entraînement AVANT de considérer les features. C'est la distribution de base 
        de survie dans le dataset.
        
        **3. Nombre de features utilisées:** {info['n_features']}
        - Features: {', '.join(info['feature_names'])}
        
        **4. Category Count (category_count_):**
        Cette matrice contient le nombre d'occurrences de chaque catégorie de feature 
        pour chaque classe. Elle est utilisée pour calculer les probabilités conditionnelles.
        
        **Interprétation:**
        Le classificateur Naive Bayes calcule P(Classe | Features) en utilisant le théorème 
        de Bayes:
        
        P(Survivant | Child, Sex) ∝ P(Child | Survivant) × P(Sex | Survivant) × P(Survivant)
        
        Les probabilités calculées (class_prior_) correspondent aux taux de survie globaux 
        que nous avons observés dans les analyses précédentes.
        """
        
        return description


def evaluate_classifier(y_true, y_pred, title="Résultats de Classification"):
    """
    Évalue les performances du classificateur
    
    Args:
        y_true: vraies valeurs
        y_pred: prédictions
        title: titre pour les graphiques
        
    Returns:
        dict avec métriques et figures
    """
    # Calculer les métriques
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, 
                                   target_names=['Mort', 'Survivant'],
                                   output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    
    # Créer les visualisations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Matrice de confusion
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
               xticklabels=['Mort', 'Survivant'],
               yticklabels=['Mort', 'Survivant'])
    axes[0].set_ylabel('Vraie classe')
    axes[0].set_xlabel('Classe prédite')
    axes[0].set_title(f'Matrice de Confusion\nAccuracy: {accuracy:.4f}')
    
    # Rapport de classification (bar plot)
    report_df = pd.DataFrame(report).transpose()
    metrics_to_plot = report_df.loc[['Mort', 'Survivant'], ['precision', 'recall', 'f1-score']]
    
    x = np.arange(len(metrics_to_plot.index))
    width = 0.25
    
    axes[1].bar(x - width, metrics_to_plot['precision'], width, label='Precision', color='skyblue')
    axes[1].bar(x, metrics_to_plot['recall'], width, label='Recall', color='lightcoral')
    axes[1].bar(x + width, metrics_to_plot['f1-score'], width, label='F1-Score', color='lightgreen')
    
    axes[1].set_ylabel('Score')
    axes[1].set_title('Métriques par Classe')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_to_plot.index)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1.1])
    
    plt.tight_layout()
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'figure': fig
    }


def compare_predictions_with_truth(df_test, y_test, y_pred, features=['Child', 'Sex']):
    """
    Compare les prédictions avec la vérité terrain
    
    Args:
        df_test: DataFrame de test
        y_test: vraies valeurs
        y_pred: prédictions
        features: features utilisées
        
    Returns:
        DataFrame avec comparaison
    """
    comparison_df = pd.DataFrame({
        'PassengerId': df_test['PassengerId'].values,
        'Name': df_test['Name'].values if 'Name' in df_test.columns else 'N/A',
        'Sex': df_test['Sex'].values,
        'Age': df_test['Age'].values,
        'Child': df_test['Child'].values,
        'Vraie_Classe': y_test.values,
        'Prédiction': y_pred,
        'Correct': (y_test.values == y_pred)
    })
    
    comparison_df['Vraie_Classe_Label'] = comparison_df['Vraie_Classe'].map({0: 'Mort', 1: 'Survivant'})
    comparison_df['Prédiction_Label'] = comparison_df['Prédiction'].map({0: 'Mort', 1: 'Survivant'})
    
    return comparison_df
