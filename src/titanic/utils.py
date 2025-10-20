"""
Fonctions utilitaires pour l'analyse du Titanic
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_titanic_data(train_path=None, test_path=None):
    """
    Charge les données du Titanic
    
    Returns:
        tuple: (train_df, test_df)
    """
    if train_path is None or test_path is None:
        # Chemin vers le dossier data depuis le module
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        data_dir = os.path.join(base_dir, 'data')
        train_path = os.path.join(data_dir, 'titanic_train.csv')
        test_path = os.path.join(data_dir, 'titanic_test.csv')
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def add_child_column(df):
    """
    Ajoute une colonne 'Child' au DataFrame
    'child' si Age < 18, 'adult' sinon
    
    Args:
        df: DataFrame pandas
        
    Returns:
        DataFrame avec la colonne 'Child' ajoutée
    """
    df_copy = df.copy()
    df_copy['Child'] = df_copy['Age'].apply(
        lambda x: 'child' if pd.notna(x) and x < 18 else 'adult'
    )
    return df_copy


def convert_to_category(df, columns):
    """
    Convertit les colonnes spécifiées en type 'category'
    
    Args:
        df: DataFrame pandas
        columns: liste des noms de colonnes
        
    Returns:
        DataFrame avec colonnes converties
    """
    df_copy = df.copy()
    for col in columns:
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].astype('category')
    return df_copy


def plot_survival_comparison(df, group_by, title, xlabel, figsize=(10, 6)):
    """
    Affiche un graphique de comparaison des taux de survie
    
    Args:
        df: DataFrame
        group_by: colonne pour grouper
        title: titre du graphique
        xlabel: label de l'axe x
        figsize: taille de la figure
        
    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Graphique 1: Nombre absolu
    survival_counts = df.groupby([group_by, 'Survived']).size().unstack(fill_value=0)
    survival_counts.plot(kind='bar', ax=axes[0], color=['#ff6b6b', '#4ecdc4'])
    axes[0].set_title(f'{title} - Nombre absolu')
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel('Nombre de passagers')
    axes[0].legend(['Mort (0)', 'Survivant (1)'])
    axes[0].grid(axis='y', alpha=0.3)
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)
    
    # Graphique 2: Pourcentage
    survival_rate = df.groupby(group_by)['Survived'].agg(['sum', 'count'])
    survival_rate['rate'] = (survival_rate['sum'] / survival_rate['count'] * 100)
    survival_rate['rate'].plot(kind='bar', ax=axes[1], color='#4ecdc4')
    axes[1].set_title(f'{title} - Taux de survie (%)')
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel('Taux de survie (%)')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].axhline(y=df['Survived'].mean() * 100, color='red', 
                    linestyle='--', label='Moyenne globale')
    axes[1].legend()
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)
    
    # Ajouter les valeurs sur les barres
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f')
    
    plt.tight_layout()
    return fig


def calculate_survival_stats(df, group_by):
    """
    Calcule les statistiques de survie par groupe
    
    Args:
        df: DataFrame
        group_by: colonne(s) pour grouper (str ou list)
        
    Returns:
        DataFrame avec statistiques
    """
    if isinstance(group_by, str):
        group_by = [group_by]
    
    stats = df.groupby(group_by).agg({
        'Survived': ['sum', 'count', 'mean']
    }).round(4)
    
    stats.columns = ['Survivants', 'Total', 'Taux de survie']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux de survie'] * 100).round(2)
    
    return stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']]
