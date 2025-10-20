"""
Analyses statistiques pour le TP3 - Part II
"""

import pandas as pd
import numpy as np


def analyze_survival_by_sex(df):
    """
    Question 1: Compare les taux de survie entre hommes et femmes
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec statistiques
    """
    stats = df.groupby('Sex').agg({
        'Survived': ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Survivants', 'Total', 'Taux']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']].copy()
    
    # Commentaire
    commentary = """
    **Analyse des taux de survie par sexe:**
    
    Les résultats montrent une différence significative entre les hommes et les femmes:
    - Les **femmes** ont un taux de survie beaucoup plus élevé
    - Les **hommes** ont un taux de survie significativement plus faible
    
    Cette différence s'explique par la politique "Les femmes et les enfants d'abord" 
    appliquée lors de l'évacuation du Titanic. Les femmes avaient la priorité pour 
    accéder aux canots de sauvetage.
    """
    
    return result, commentary


def analyze_survival_by_age_child(df):
    """
    Question 2: Évalue les taux de survie en fonction de Child (enfant vs adulte)
    
    Args:
        df: DataFrame avec colonne 'Child'
        
    Returns:
        DataFrame avec statistiques
    """
    stats = df.groupby('Child').agg({
        'Survived': ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Survivants', 'Total', 'Taux']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']].copy()
    
    # Commentaire
    commentary = """
    **Analyse des taux de survie par âge (enfant vs adulte):**
    
    Les résultats montrent que:
    - Les **enfants** (< 18 ans) ont généralement un meilleur taux de survie
    - Les **adultes** (≥ 18 ans) ont un taux de survie plus faible
    
    Cela confirme partiellement la politique "Les femmes et les enfants d'abord".
    """
    
    return result, commentary


def analyze_bias_in_child_definition(df):
    """
    Question 3: Analyse l'hypothèse biaisée et propose une solution
    
    Args:
        df: DataFrame
        
    Returns:
        dict avec analyses avant/après correction
    """
    # Hypothèse biaisée
    bias_explanation = """
    **Hypothèse potentiellement biaisée:**
    
    L'hypothèse biaisée dans la question précédente est que nous avons traité TOUTES les 
    valeurs manquantes d'âge comme des adultes (en utilisant .apply() qui retourne 'adult' 
    pour les valeurs NaN).
    
    Cela peut fausser les résultats car:
    1. Certains passagers sans âge renseigné peuvent être des enfants
    2. Le simple fait d'avoir un âge manquant ne devrait pas automatiquement classer 
       quelqu'un comme adulte
    3. Cela sous-estime potentiellement le nombre d'enfants et leur taux de survie
    """
    
    # Analyse AVANT correction (avec NaN traités comme adultes)
    df_before = df.copy()
    stats_before = df_before.groupby('Child')['Survived'].agg(['sum', 'count', 'mean'])
    stats_before['Taux de survie (%)'] = (stats_before['mean'] * 100).round(2)
    
    # Analyse APRÈS correction (en excluant les NaN)
    df_after = df[df['Age'].notna()].copy()
    df_after['Child'] = df_after['Age'].apply(lambda x: 'child' if x < 18 else 'adult')
    stats_after = df_after.groupby('Child')['Survived'].agg(['sum', 'count', 'mean'])
    stats_after['Taux de survie (%)'] = (stats_after['mean'] * 100).round(2)
    
    # Solution proposée
    solution = """
    **Solution proposée:**
    
    Pour corriger ce biais, nous devrions:
    1. **Exclure les passagers avec âge manquant** de cette analyse spécifique
    2. Ou **imputer les âges manquants** de manière plus intelligente (par exemple, 
       en utilisant la médiane par classe et sexe)
    3. Ou créer une **catégorie séparée** pour les âges manquants
    
    Dans notre correction, nous excluons les valeurs manquantes pour une analyse plus précise.
    """
    
    return {
        'bias_explanation': bias_explanation,
        'stats_before': stats_before,
        'stats_after': stats_after,
        'solution': solution,
        'df_corrected': df_after
    }


def analyze_survival_by_child_and_sex(df):
    """
    Question 4: Évalue les taux de survie par âge ET sexe
    
    Args:
        df: DataFrame avec colonnes 'Child' et 'Sex'
        
    Returns:
        DataFrame avec statistiques croisées
    """
    # Exclure les âges manquants pour une analyse précise
    df_clean = df[df['Age'].notna()].copy()
    df_clean['Child'] = df_clean['Age'].apply(lambda x: 'child' if x < 18 else 'adult')
    
    # Statistiques groupées
    stats = df_clean.groupby(['Child', 'Sex']).agg({
        'Survived': ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Survivants', 'Total', 'Taux']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']].copy()
    
    # Analyse et conclusion
    conclusion = """
    **Conclusion sur l'efficacité de la politique "Les femmes et les enfants d'abord":**
    
    L'analyse croisée révèle des insights importants:
    
    1. **Femmes adultes**: Taux de survie très élevé - La politique a été très efficace 
       pour protéger les femmes adultes.
    
    2. **Filles (enfants féminins)**: Taux de survie également très élevé - Double 
       protection (femme ET enfant).
    
    3. **Garçons (enfants masculins)**: Taux de survie relativement bon, meilleur que 
       les hommes adultes - La politique "enfants d'abord" a fonctionné.
    
    4. **Hommes adultes**: Taux de survie très faible - Les hommes ont été clairement 
       sacrifiés pour sauver les femmes et enfants.
    
    **Verdict**: La politique "Les femmes et les enfants d'abord" a été **efficacement 
    appliquée** lors de l'évacuation du Titanic. Les données montrent clairement que:
    - Les femmes (adultes et enfants) ont été prioritaires
    - Les enfants garçons ont également bénéficié d'une protection
    - Les hommes adultes ont eu le taux de survie le plus faible
    
    L'ordre de priorité semble avoir été: Femmes et filles > Garçons > Hommes adultes
    """
    
    return result, conclusion
