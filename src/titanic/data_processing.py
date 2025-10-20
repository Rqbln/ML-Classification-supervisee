"""
Traitement et préparation des données pour la classification
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def prepare_data_for_naive_bayes(df, features=['Child', 'Sex'], target='Survived'):
    """
    Prépare les données pour la classification Naive Bayes
    
    Args:
        df: DataFrame
        features: liste des features à utiliser
        target: variable cible
        
    Returns:
        tuple: (X, y) avec X encodé et y
    """
    df_clean = df.dropna(subset=features + [target])
    
    X = df_clean[features].copy()
    y = df_clean[target].copy()
    
    # Encoder les variables catégorielles
    le_dict = {}
    X_encoded = X.copy()
    
    for col in features:
        if X[col].dtype == 'object' or X[col].dtype.name == 'category':
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            le_dict[col] = le
    
    return X_encoded, y, le_dict


def encode_features_with_dummies(df, features=['Child', 'Sex']):
    """
    Encode les features avec pd.get_dummies
    
    Args:
        df: DataFrame
        features: liste des features
        
    Returns:
        DataFrame encodé
    """
    df_clean = df.dropna(subset=features)
    X = pd.get_dummies(df_clean[features], drop_first=True)
    return X


def add_age_groups(df):
    """
    Ajoute des groupes d'âge plus détaillés
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec colonne AgeGroup
    """
    df_copy = df.copy()
    df_copy['AgeGroup'] = pd.cut(
        df_copy['Age'], 
        bins=[0, 12, 18, 35, 60, 100],
        labels=['Enfant (0-12)', 'Adolescent (13-18)', 
                'Adulte (19-35)', 'Adulte mûr (36-60)', 
                'Senior (60+)']
    )
    return df_copy


def handle_missing_ages(df, method='median'):
    """
    Traite les valeurs manquantes dans la colonne Age
    
    Args:
        df: DataFrame
        method: 'median', 'mean', ou 'drop'
        
    Returns:
        DataFrame avec ages traités
    """
    df_copy = df.copy()
    
    if method == 'median':
        df_copy['Age'].fillna(df_copy['Age'].median(), inplace=True)
    elif method == 'mean':
        df_copy['Age'].fillna(df_copy['Age'].mean(), inplace=True)
    elif method == 'drop':
        df_copy = df_copy.dropna(subset=['Age'])
    
    return df_copy
