"""
Analyses pour la Part II - Risque Cardiaque (Heart Disease UCI)
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


def load_heart_disease_data(filepath=None):
    """
    Charge les données Heart Disease UCI
    
    Args:
        filepath: chemin vers le fichier CSV
        
    Returns:
        DataFrame
    """
    if filepath is None:
        # Chemin vers le dossier data depuis le module
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        data_dir = os.path.join(base_dir, 'data')
        filepath = os.path.join(data_dir, 'heart-disease-UCI.csv')
    
    df = pd.read_csv(filepath)
    return df


def analyze_missing_data(df):
    """
    Analyse les données manquantes
    
    Args:
        df: DataFrame
        
    Returns:
        dict avec statistiques et commentaire
    """
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    
    missing_df = pd.DataFrame({
        'Colonne': missing_count.index,
        'Valeurs manquantes': missing_count.values,
        'Pourcentage (%)': missing_pct.values
    }).sort_values('Valeurs manquantes', ascending=False)
    
    total_missing = missing_count.sum()
    
    if total_missing == 0:
        commentary = """
        **Analyse des données manquantes:**
        
        ✅ **Excellente nouvelle!** Le dataset ne contient AUCUNE donnée manquante.
        
        Toutes les variables sont complètes, ce qui facilite grandement l'analyse et 
        la modélisation sans nécessiter d'imputation.
        """
    else:
        commentary = f"""
        **Analyse des données manquantes:**
        
        ⚠️ Le dataset contient {total_missing} valeurs manquantes au total.
        
        Variables concernées: {missing_df[missing_df['Valeurs manquantes'] > 0]['Colonne'].tolist()}
        
        Ces données manquantes devront être traitées par imputation ou suppression avant 
        la modélisation.
        """
    
    return {
        'missing_df': missing_df,
        'total_missing': total_missing,
        'commentary': commentary
    }


def analyze_target_distribution(df, target='target'):
    """
    Analyse la distribution de la variable cible
    
    Args:
        df: DataFrame
        target: nom de la colonne cible
        
    Returns:
        dict avec statistiques et commentaire
    """
    distribution = df[target].value_counts().sort_index()
    proportions = df[target].value_counts(normalize=True).sort_index() * 100
    
    stats_df = pd.DataFrame({
        'Classe': ['Pas de maladie (0)', 'Maladie cardiaque (1)'],
        'Nombre': distribution.values,
        'Proportion (%)': proportions.values.round(2)
    })
    
    # Analyse de l'équilibre
    balance_ratio = min(proportions.values) / max(proportions.values)
    
    if balance_ratio > 0.8:
        balance_comment = "**Classes très équilibrées** - Bon pour la modélisation"
    elif balance_ratio > 0.6:
        balance_comment = "**Classes relativement équilibrées** - Acceptable"
    elif balance_ratio > 0.4:
        balance_comment = "**Déséquilibre modéré** - Peut nécessiter des techniques de rééquilibrage"
    else:
        balance_comment = "**Déséquilibre important** - Techniques de rééquilibrage recommandées"
    
    commentary = f"""
    **Analyse de l'équilibre des classes:**
    
    - **Patients sans maladie**: {distribution[0]} ({proportions[0]:.1f}%)
    - **Patients avec maladie**: {distribution[1]} ({proportions[1]:.1f}%)
    
    **Ratio d'équilibre**: {balance_ratio:.2f}
    
    {balance_comment}
    
    {"Ce dataset est bien équilibré, ce qui permet d'utiliser l'accuracy comme métrique fiable." if balance_ratio > 0.6 else "Le déséquilibre peut biaiser les prédictions vers la classe majoritaire."}
    """
    
    return {
        'stats_df': stats_df,
        'distribution': distribution,
        'proportions': proportions,
        'balance_ratio': balance_ratio,
        'commentary': commentary
    }


def analyze_disease_by_sex(df, target='target', sex_col='sex'):
    """
    Taux de maladie par sexe
    
    Args:
        df: DataFrame
        target: colonne cible
        sex_col: colonne sexe (0=femme, 1=homme typiquement)
        
    Returns:
        DataFrame avec statistiques et commentaire
    """
    stats = df.groupby(sex_col).agg({
        target: ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Avec maladie', 'Total', 'Taux']
    stats['Sans maladie'] = stats['Total'] - stats['Avec maladie']
    stats['Taux de maladie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Avec maladie', 'Sans maladie', 'Taux de maladie (%)']].copy()
    
    # Mapping des sexes (peut varier selon le dataset)
    result.index = result.index.map({0: 'Femme', 1: 'Homme'})
    
    commentary = """
    **Analyse du taux de maladie par sexe:**
    
    Les résultats montrent des différences potentielles entre hommes et femmes.
    
    Facteurs à considérer:
    - Différences biologiques (hormones, anatomie)
    - Différences de mode de vie
    - Accès aux soins de santé
    - Facteurs de risque spécifiques au sexe
    
    Le sexe est un facteur de risque important pour les maladies cardiaques.
    """
    
    return result, commentary


def create_age_groups(df, age_col='age'):
    """
    Crée des groupes d'âge
    
    Args:
        df: DataFrame
        age_col: nom de la colonne age
        
    Returns:
        DataFrame avec colonne AgeGroup
    """
    df_copy = df.copy()
    
    # Créer les tranches d'âge
    df_copy['AgeGroup'] = pd.cut(
        df_copy[age_col],
        bins=[0, 40, 55, 100],
        labels=['Moins de 40', '40-55', 'Plus de 55'],
        include_lowest=True
    )
    
    return df_copy


def analyze_disease_by_age_group(df, target='target'):
    """
    Taux de maladie par groupe d'âge
    
    Args:
        df: DataFrame avec colonne AgeGroup
        target: colonne cible
        
    Returns:
        DataFrame avec statistiques
    """
    stats = df.groupby('AgeGroup').agg({
        target: ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Avec maladie', 'Total', 'Taux']
    stats['Sans maladie'] = stats['Total'] - stats['Avec maladie']
    stats['Taux de maladie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Avec maladie', 'Sans maladie', 'Taux de maladie (%)']].copy()
    
    commentary = """
    **Analyse du taux de maladie par groupe d'âge:**
    
    L'âge est un facteur de risque majeur pour les maladies cardiovasculaires.
    
    On s'attend généralement à:
    - Taux plus faible chez les jeunes (< 40 ans)
    - Taux modéré dans la tranche 40-55 ans
    - Taux plus élevé chez les seniors (> 55 ans)
    
    Le vieillissement entraîne une détérioration progressive du système cardiovasculaire.
    """
    
    return result, commentary


def analyze_disease_by_sex_and_age(df, target='target', sex_col='sex'):
    """
    Analyse croisée sexe × âge
    
    Args:
        df: DataFrame avec AgeGroup
        target: colonne cible
        sex_col: colonne sexe
        
    Returns:
        DataFrame avec statistiques croisées
    """
    stats = df.groupby([sex_col, 'AgeGroup']).agg({
        target: ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Avec maladie', 'Total', 'Taux']
    stats['Sans maladie'] = stats['Total'] - stats['Avec maladie']
    stats['Taux de maladie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Avec maladie', 'Sans maladie', 'Taux de maladie (%)']].copy()
    
    # Renommer l'index
    result.index = result.index.set_levels(
        result.index.levels[0].map({0: 'Femme', 1: 'Homme'}),
        level=0
    )
    
    commentary = """
    **Analyse croisée Sexe × Âge:**
    
    Cette analyse permet d'identifier:
    - Les groupes les plus à risque
    - Les interactions entre sexe et âge
    - Les profils de patients nécessitant une surveillance accrue
    
    Typiquement, on observe que:
    - Les hommes âgés ont souvent le risque le plus élevé
    - Les femmes jeunes ont généralement le risque le plus faible
    - La ménopause augmente le risque chez les femmes
    """
    
    return result, commentary


def analyze_disease_by_cp(df, target='target', cp_col='cp'):
    """
    Taux de maladie par type de douleur thoracique
    
    Args:
        df: DataFrame
        target: colonne cible
        cp_col: colonne chest pain type
        
    Returns:
        DataFrame avec statistiques
    """
    stats = df.groupby(cp_col).agg({
        target: ['sum', 'count', 'mean']
    })
    
    stats.columns = ['Avec maladie', 'Total', 'Taux']
    stats['Sans maladie'] = stats['Total'] - stats['Avec maladie']
    stats['Taux de maladie (%)'] = (stats['Taux'] * 100).round(2)
    
    result = stats[['Total', 'Avec maladie', 'Sans maladie', 'Taux de maladie (%)']].copy()
    
    # Mapping des types de douleur (selon UCI Heart Disease dataset)
    cp_mapping = {
        0: 'Angine typique',
        1: 'Angine atypique',
        2: 'Douleur non-angineuse',
        3: 'Asymptomatique'
    }
    result.index = result.index.map(cp_mapping)
    
    commentary = """
    **Analyse du taux de maladie par type de douleur thoracique (cp):**
    
    Types de douleur thoracique:
    - **Angine typique (0)**: Douleur classique liée à une maladie cardiaque
    - **Angine atypique (1)**: Symptômes moins typiques
    - **Douleur non-angineuse (2)**: Douleur thoracique d'autre origine
    - **Asymptomatique (3)**: Pas de douleur thoracique
    
    **Interprétation:**
    - L'angine typique est fortement associée aux maladies cardiaques
    - Les patients asymptomatiques peuvent avoir un risque plus faible
    - Cependant, certaines maladies cardiaques peuvent être silencieuses
    
    La douleur thoracique est un **symptôme crucial** pour le diagnostic.
    """
    
    return result, commentary


def create_cholesterol_ranges(df, chol_col='chol'):
    """
    Crée des catégories de cholestérol
    
    Args:
        df: DataFrame
        chol_col: colonne cholestérol
        
    Returns:
        DataFrame avec colonne CholesterolRange
    """
    df_copy = df.copy()
    
    # Créer les tranches de cholestérol (en mg/dL)
    # < 200: Souhaitable
    # 200-240: Limite haute
    # > 240: Élevé
    df_copy['CholesterolRange'] = pd.cut(
        df_copy[chol_col],
        bins=[0, 200, 240, np.inf],
        labels=['<200 (Normal)', '200-240 (Limite)', '240+ (Élevé)'],
        include_lowest=True
    )
    
    return df_copy
