"""
Analyses pour la Part C - Taux de survie et classe sociale
"""

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


def analyze_survival_by_class(df):
    """
    Question C.1: Affiche les taux de survie pour les 3 classes
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec statistiques par classe
    """
    stats = df.groupby('Pclass').agg({
        'Survived': ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Survivants', 'Total', 'Taux']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']].copy()
    
    commentary = """
    **Analyse des taux de survie par classe sociale:**
    
    Les résultats montrent une corrélation claire entre la classe et la survie:
    - **1ère classe**: Taux de survie le plus élevé - Les passagers les plus riches ont été privilégiés
    - **2ème classe**: Taux de survie intermédiaire
    - **3ème classe**: Taux de survie le plus faible - Les passagers les plus pauvres ont été désavantagés
    
    Cela reflète les inégalités sociales de l'époque et l'accès différencié aux canots de sauvetage.
    """
    
    return result, commentary


def create_fare_categories(df):
    """
    Question C.2b: Crée l'attribut Fare2 avec catégories de prix
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec colonne Fare2
    """
    df_copy = df.copy()
    
    # Créer les catégories avec pd.cut
    df_copy['Fare2'] = pd.cut(
        df_copy['Fare'],
        bins=[-np.inf, 10, 20, 30, np.inf],
        labels=['<10', '10-20', '20-30', '30+'],
        include_lowest=True
    )
    
    # Gérer les valeurs manquantes
    df_copy['Fare2'] = df_copy['Fare2'].cat.add_categories(['NA'])
    df_copy.loc[df_copy['Fare'].isna(), 'Fare2'] = 'NA'
    
    # Convertir en category
    df_copy['Fare2'] = df_copy['Fare2'].astype('category')
    
    return df_copy


def test_independence_pclass_fare2(df):
    """
    Question C.3: Test d'indépendance entre Pclass et Fare2
    
    Args:
        df: DataFrame avec Pclass et Fare2
        
    Returns:
        dict avec résultats du test
    """
    # Table de contingence
    contingency_table = pd.crosstab(df['Pclass'], df['Fare2'])
    
    # Test du chi-carré
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)
    
    # Interprétation
    alpha = 0.05
    is_independent = p_value > alpha
    
    interpretation = f"""
    **Test du Chi-carré d'indépendance:**
    
    - **Statistique Chi²**: {chi2:.4f}
    - **p-value**: {p_value:.4e}
    - **Degrés de liberté**: {dof}
    - **Seuil α**: {alpha}
    
    **Conclusion**: 
    """
    
    if is_independent:
        interpretation += f"""
    Les variables Pclass et Fare2 sont **INDÉPENDANTES** (p-value = {p_value:.4f} > {alpha}).
    Il n'y a pas de relation statistiquement significative entre la classe et la tranche de tarif.
    """
    else:
        interpretation += f"""
    Les variables Pclass et Fare2 sont **DÉPENDANTES** (p-value = {p_value:.4e} < {alpha}).
    Il existe une relation statistiquement significative entre la classe et la tranche de tarif.
    
    **Explication**: Les passagers de 1ère classe paient généralement des tarifs plus élevés,
    les passagers de 2ème classe des tarifs moyens, et les passagers de 3ème classe des tarifs
    plus faibles. Cette dépendance est logique et attendue.
    """
    
    return {
        'contingency_table': contingency_table,
        'chi2': chi2,
        'p_value': p_value,
        'dof': dof,
        'expected': expected,
        'is_independent': is_independent,
        'interpretation': interpretation
    }


def analyze_survival_by_fare2(df):
    """
    Question C.4: Taux de survie en fonction de Fare2
    
    Args:
        df: DataFrame avec Fare2
        
    Returns:
        DataFrame avec statistiques
    """
    stats = df.groupby('Fare2').agg({
        'Survived': ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Survivants', 'Total', 'Taux']
    stats['Morts'] = stats['Total'] - stats['Survivants']
    stats['Taux de survie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Survivants', 'Morts', 'Taux de survie (%)']].copy()
    
    # Ordonner par catégorie de prix
    order = ['<10', '10-20', '20-30', '30+', 'NA']
    result = result.reindex([cat for cat in order if cat in result.index])
    
    commentary = """
    **Analyse des taux de survie par tranche de tarif:**
    
    On observe une **corrélation positive** entre le prix du billet et le taux de survie:
    - **Tarifs élevés (30+)**: Taux de survie le plus élevé
    - **Tarifs moyens (20-30, 10-20)**: Taux de survie intermédiaires
    - **Tarifs faibles (<10)**: Taux de survie plus faible
    
    **Interprétation**: 
    1. Les passagers qui payaient plus cher avaient probablement de meilleures cabines,
       situées plus près des ponts supérieurs et des canots de sauvetage.
    2. Le prix du billet est corrélé à la classe sociale, qui influençait l'accès aux secours.
    3. Les passagers plus riches avaient potentiellement plus d'influence pour obtenir
       une place dans les canots.
    
    Cela confirme que la richesse était un facteur déterminant de survie sur le Titanic.
    """
    
    return result, commentary
