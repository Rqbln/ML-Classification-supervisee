"""
Machine Learning I - TP 3 - Interface Complète
Toutes les parties du TP dans une seule application
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Imports des modules personnalisés - TITANIC
from src.titanic.utils import (
    load_titanic_data, 
    add_child_column, 
    convert_to_category,
    plot_survival_comparison,
    calculate_survival_stats
)
from src.titanic.analysis import (
    analyze_survival_by_sex,
    analyze_survival_by_age_child,
    analyze_bias_in_child_definition,
    analyze_survival_by_child_and_sex
)
from src.titanic.analysis_part_c import (
    analyze_survival_by_class,
    create_fare_categories,
    test_independence_pclass_fare2,
    analyze_survival_by_fare2
)
from src.titanic.naive_bayes import (
    TitanicNaiveBayesClassifier,
    evaluate_classifier,
    compare_predictions_with_truth
)
from src.titanic.decision_tree_models import (
    TitanicDecisionTreeClassifier,
    compare_models_performance,
    plot_models_comparison,
    prepare_data_with_all_features
)

# Imports des modules personnalisés - HEART DISEASE
from src.heart_disease.analysis import (
    load_heart_disease_data,
    analyze_missing_data,
    analyze_target_distribution,
    analyze_disease_by_sex,
    create_age_groups,
    analyze_disease_by_age_group,
    analyze_disease_by_sex_and_age,
    analyze_disease_by_cp,
    create_cholesterol_ranges
)
from src.heart_disease.models import (
    split_heart_disease_data,
    HeartDiseaseNaiveBayesClassifier,
    HeartDiseaseDecisionTreeClassifier,
    visualize_evaluation_results
)

# Configuration de la page
st.set_page_config(
    page_title="TP3 - Classification Titanic - Complet",
    page_icon="🚢",
    layout="wide"
)

# Titre principal
st.title("🚢 TP 3 - Classification Supervisée - Interface Complète")
st.markdown("**Machine Learning I - Analyse du Dataset Titanic**")
st.markdown("---")

# Sidebar pour navigation
st.sidebar.title("📑 Navigation")
st.sidebar.markdown("### Sélectionnez une partie du TP")

part = st.sidebar.radio(
    "Partie:",
    ["🏠 Accueil",
     "TITANIC - Part A: Analyse Préliminaire",
     "TITANIC - Part B: Femmes et Enfants",
     "TITANIC - Part C: Classe Sociale",
     "TITANIC - Part D: Modèles Avancés",
     "TITANIC - 📊 Comparaison Finale",
     "❤️ HEART - Part A: Analyse & Facteurs",
     "❤️ HEART - Part B: Cholestérol",
     "❤️ HEART - Part C: Modèles ML",
     "❤️ HEART - 📊 Comparaison"]
)

st.sidebar.markdown("---")

# Chargement des données TITANIC
@st.cache_data
def load_all_data():
    """Charge et prépare toutes les données Titanic"""
    train_df, test_df = load_titanic_data()
    
    # Ajouter Child
    train_df = add_child_column(train_df)
    test_df = add_child_column(test_df)
    
    # Convertir Pclass en category
    train_df['Pclass'] = train_df['Pclass'].astype('category')
    test_df['Pclass'] = test_df['Pclass'].astype('category')
    
    # Créer Fare2
    train_df = create_fare_categories(train_df)
    test_df = create_fare_categories(test_df)
    
    return train_df, test_df

train_df, test_df = load_all_data()

# Chargement des données HEART DISEASE
@st.cache_data
def load_heart_data_full():
    """Charge et prépare les données Heart Disease"""
    try:
        heart_df = load_heart_disease_data()
        # Créer les groupes d'âge
        heart_df = create_age_groups(heart_df)
        # Créer les catégories de cholestérol
        heart_df = create_cholesterol_ranges(heart_df)
        return heart_df
    except FileNotFoundError:
        return None

# Vérifier si le fichier Heart Disease existe
try:
    heart_df_full = load_heart_data_full()
    heart_data_available = heart_df_full is not None
except:
    heart_data_available = False
    heart_df_full = None

# Stockage des résultats dans session_state
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}

# Stockage des résultats Heart Disease
if 'heart_model_results' not in st.session_state:
    st.session_state.heart_model_results = {}
if 'heart_train_test_split' not in st.session_state:
    st.session_state.heart_train_test_split = None

# ============================================================================
# PART A - ANALYSE PRÉLIMINAIRE (simplifié car déjà couvert)
# ============================================================================

if part == "🏠 Accueil":
    st.header("🏠 Bienvenue dans le TP3 - Classification Supervisée")
    
    st.markdown("""
    ## 📚 Contenu du TP
    
    Ce TP couvre deux datasets différents pour l'apprentissage de la classification supervisée:
    
    ### 🚢 PART I: Dataset Titanic
    
    **Objectif**: Prédire la survie des passagers du Titanic
    
    - **Part A**: Analyse préliminaire des données
    - **Part B**: "Les femmes et les enfants d'abord" - Analyse par sexe et âge
    - **Part C**: Influence de la classe sociale et du prix du billet
    - **Part D**: Modèles avancés (Naive Bayes et Arbres de Décision)
    - **Comparaison**: Vue d'ensemble de tous les modèles Titanic
    
    ### ❤️ PART II: Dataset Heart Disease UCI
    
    **Objectif**: Prédire le risque de maladie cardiaque
    
    - **Part A**: Analyse préliminaire et facteurs de risque (sexe, âge)
    - **Part B**: Analyse du cholestérol et douleurs thoraciques
    - **Part C**: Modèles ML (Naive Bayes et Arbres de Décision)
    - **Comparaison**: Vue d'ensemble de tous les modèles Heart Disease
    
    ---
    
    ## 🎯 Compétences développées
    
    - 📊 Analyse exploratoire de données (EDA)
    - 🔍 Feature engineering et préparation des données
    - 🤖 Classification avec Naive Bayes
    - 🌳 Classification avec Arbres de Décision
    - 📈 Évaluation de modèles (accuracy, precision, recall, F1-score)
    - 📉 Visualisation de données et résultats
    - 🔬 Tests statistiques (Chi², groupby, crosstabs)
    
    ---
    
    ## 🚀 Navigation
    
    Utilisez la **barre latérale** pour naviguer entre les différentes parties du TP.
    
    Les modèles entraînés sont automatiquement sauvegardés pour comparaison dans les sections finales.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **📊 Dataset Titanic**
        
        - ~600 passagers (train)
        - ~300 passagers (test)
        - Variable cible: Survived (0/1)
        - Features: Classe, Sexe, Âge, Tarif, etc.
        """)
    
    with col2:
        st.success("""
        **❤️ Dataset Heart Disease**
        
        - 303 patients au total
        - Split 80/20 train/test
        - Variable cible: target (0/1)
        - Features: Âge, Sexe, Cholestérol, etc.
        """)

elif part == "TITANIC - Part A: Analyse Préliminaire":
    st.header("📊 Part A - Analyse Préliminaire du Dataset Titanic")
    
    sub_section = st.selectbox(
        "Choisissez une section:",
        ["Question 1: Chargement et aperçu des données",
         "Question 2: Distribution de la variable cible",
         "Question 3: Analyse des données manquantes",
         "Question 4: Visualisations exploratoires"]
    )
    
    if sub_section == "Question 1: Chargement et aperçu des données":
        st.subheader("Question 1: Chargement et aperçu des données")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total passagers (train)", len(train_df))
        with col2:
            st.metric("Total passagers (test)", len(test_df))
        with col3:
            st.metric("Nombre de variables", len(train_df.columns))
        
        st.markdown("#### Aperçu du dataset d'entraînement")
        st.dataframe(train_df.head(10))
        
        st.markdown("#### Types de variables")
        types_df = pd.DataFrame({
            'Variable': train_df.columns,
            'Type': train_df.dtypes.astype(str).values,
            'Non-null': train_df.count().values,
            'Null': train_df.isna().sum().values
        })
        st.dataframe(types_df)
        
        st.markdown("#### Description statistique")
        st.dataframe(train_df.describe())
    
    elif sub_section == "Question 2: Distribution de la variable cible":
        st.subheader("Question 2: Distribution de la variable cible (Survived)")
        
        survival_counts = train_df['Survived'].value_counts()
        survival_pct = train_df['Survived'].value_counts(normalize=True) * 100
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Statistiques")
            stats_df = pd.DataFrame({
                'Classe': ['Décédés (0)', 'Survivants (1)'],
                'Nombre': survival_counts.values,
                'Pourcentage': [f"{p:.1f}%" for p in survival_pct.values]
            })
            st.dataframe(stats_df, width=500)
            
            st.metric("Taux de survie global", f"{train_df['Survived'].mean():.2%}")
            
            if survival_pct[0] > 55:
                st.warning("⚠️ Dataset déséquilibré: plus de décès que de survivants")
            else:
                st.success("✅ Dataset relativement équilibré")
        
        with col2:
            st.markdown("#### Visualisations")
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Bar plot
            axes[0].bar(['Décédés', 'Survivants'], survival_counts.values, 
                       color=['#ff6b6b', '#4ecdc4'])
            axes[0].set_title('Nombre de passagers')
            axes[0].set_ylabel('Nombre')
            for i, v in enumerate(survival_counts.values):
                axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
            
            # Pie chart
            axes[1].pie(survival_counts.values, 
                       labels=['Décédés', 'Survivants'],
                       autopct='%1.1f%%',
                       colors=['#ff6b6b', '#4ecdc4'],
                       startangle=90)
            axes[1].set_title('Proportion')
            
            plt.tight_layout()
            st.pyplot(fig)
        
        st.info(f"""
        **Observations:**
        - {survival_counts[0]} passagers sont décédés ({survival_pct[0]:.1f}%)
        - {survival_counts[1]} passagers ont survécu ({survival_pct[1]:.1f}%)
        - Le dataset est déséquilibré avec ~62% de décès
        """)
    
    elif sub_section == "Question 3: Analyse des données manquantes":
        st.subheader("Question 3: Analyse des données manquantes")
        
        missing_data = train_df.isna().sum()
        missing_pct = (missing_data / len(train_df)) * 100
        
        missing_df = pd.DataFrame({
            'Variable': train_df.columns,
            'Valeurs manquantes': missing_data.values,
            'Pourcentage': missing_pct.values
        })
        missing_df = missing_df[missing_df['Valeurs manquantes'] > 0].sort_values('Pourcentage', ascending=False)
        
        if len(missing_df) > 0:
            st.markdown("#### Variables avec données manquantes")
            st.dataframe(missing_df, width=700)
            
            # Visualisation
            fig, ax = plt.subplots(figsize=(10, 6))
            missing_df.plot(kind='barh', x='Variable', y='Pourcentage', ax=ax, color='coral', legend=False)
            ax.set_xlabel('Pourcentage de valeurs manquantes (%)')
            ax.set_title('Analyse des données manquantes')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            
            st.markdown("#### Actions recommandées")
            for idx, row in missing_df.iterrows():
                var = row['Variable']
                pct = row['Pourcentage']
                if pct > 70:
                    st.error(f"**{var}**: {pct:.1f}% manquant → Envisager de supprimer cette colonne")
                elif pct > 20:
                    st.warning(f"**{var}**: {pct:.1f}% manquant → Imputation nécessaire (médiane/mode)")
                else:
                    st.info(f"**{var}**: {pct:.1f}% manquant → Imputation simple possible")
        else:
            st.success("✅ Aucune donnée manquante dans le dataset!")
    
    elif sub_section == "Question 4: Visualisations exploratoires":
        st.subheader("Question 4: Visualisations exploratoires")
        
        viz_type = st.selectbox(
            "Choisissez une visualisation:",
            ["Distribution de l'âge",
             "Survie par sexe",
             "Survie par classe",
             "Distribution du prix du billet",
             "Matrice de corrélation",
             "Survie par port d'embarquement"]
        )
        
        if viz_type == "Distribution de l'âge":
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Histogramme global
            train_df['Age'].dropna().hist(bins=30, ax=axes[0], color='skyblue', edgecolor='black')
            axes[0].set_title('Distribution de l\'âge (tous passagers)')
            axes[0].set_xlabel('Âge')
            axes[0].set_ylabel('Fréquence')
            axes[0].axvline(train_df['Age'].median(), color='red', linestyle='--', label=f'Médiane: {train_df["Age"].median():.1f}')
            axes[0].legend()
            
            # Par survie
            train_df[train_df['Survived']==0]['Age'].dropna().hist(bins=30, ax=axes[1], alpha=0.5, label='Décédés', color='#ff6b6b')
            train_df[train_df['Survived']==1]['Age'].dropna().hist(bins=30, ax=axes[1], alpha=0.5, label='Survivants', color='#4ecdc4')
            axes[1].set_title('Distribution de l\'âge par survie')
            axes[1].set_xlabel('Âge')
            axes[1].set_ylabel('Fréquence')
            axes[1].legend()
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("""
            **Observations:**
            - La majorité des passagers ont entre 20 et 40 ans
            - Les enfants (< 18 ans) semblent avoir un meilleur taux de survie
            - Distribution assez similaire entre survivants et décédés
            """)
        
        elif viz_type == "Survie par sexe":
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Taux de survie
            survival_by_sex = train_df.groupby('Sex')['Survived'].agg(['sum', 'count', 'mean'])
            axes[0].bar(survival_by_sex.index, survival_by_sex['mean'] * 100, color=['#ff6b6b', '#4ecdc4'])
            axes[0].set_title('Taux de survie par sexe')
            axes[0].set_ylabel('Taux de survie (%)')
            axes[0].set_xlabel('Sexe')
            for i, (idx, val) in enumerate(zip(survival_by_sex.index, survival_by_sex['mean'] * 100)):
                axes[0].text(i, val + 2, f'{val:.1f}%', ha='center', fontweight='bold')
            
            # Répartition
            pd.crosstab(train_df['Sex'], train_df['Survived']).plot(kind='bar', stacked=True, ax=axes[1], color=['#ff6b6b', '#4ecdc4'])
            axes[1].set_title('Répartition survie par sexe')
            axes[1].set_ylabel('Nombre de passagers')
            axes[1].set_xlabel('Sexe')
            axes[1].legend(['Décédés', 'Survivants'])
            axes[1].set_xticklabels(['Femme', 'Homme'], rotation=0)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.success(f"""
            **Insights clés:**
            - Femmes: {survival_by_sex.loc['female', 'mean']*100:.1f}% de survie
            - Hommes: {survival_by_sex.loc['male', 'mean']*100:.1f}% de survie
            - Les femmes ont **4× plus** de chances de survie que les hommes
            - Politique "femmes et enfants d'abord" clairement visible
            """)
        
        elif viz_type == "Survie par classe":
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Taux de survie
            survival_by_class = train_df.groupby('Pclass')['Survived'].agg(['sum', 'count', 'mean'])
            axes[0].bar(survival_by_class.index.astype(str), survival_by_class['mean'] * 100, color=['gold', 'silver', '#cd7f32'])
            axes[0].set_title('Taux de survie par classe')
            axes[0].set_ylabel('Taux de survie (%)')
            axes[0].set_xlabel('Classe')
            for i, val in enumerate(survival_by_class['mean'] * 100):
                axes[0].text(i, val + 2, f'{val:.1f}%', ha='center', fontweight='bold')
            
            # Répartition
            pd.crosstab(train_df['Pclass'], train_df['Survived']).plot(kind='bar', stacked=True, ax=axes[1], color=['#ff6b6b', '#4ecdc4'])
            axes[1].set_title('Répartition survie par classe')
            axes[1].set_ylabel('Nombre de passagers')
            axes[1].set_xlabel('Classe')
            axes[1].legend(['Décédés', 'Survivants'])
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.warning(f"""
            **Impact de la classe sociale:**
            - 1ère classe: {survival_by_class.loc[1, 'mean']*100:.1f}% de survie
            - 2ème classe: {survival_by_class.loc[2, 'mean']*100:.1f}% de survie
            - 3ème classe: {survival_by_class.loc[3, 'mean']*100:.1f}% de survie
            - La classe sociale a un impact **majeur** sur la survie
            """)
        
        elif viz_type == "Distribution du prix du billet":
            fig, ax = plt.subplots(figsize=(12, 6))
            train_df['Fare'].hist(bins=50, ax=ax, color='lightgreen', edgecolor='black')
            ax.set_title('Distribution du prix du billet (Fare)')
            ax.set_xlabel('Prix (£)')
            ax.set_ylabel('Fréquence')
            ax.axvline(train_df['Fare'].median(), color='red', linestyle='--', label=f'Médiane: £{train_df["Fare"].median():.2f}')
            ax.axvline(train_df['Fare'].mean(), color='orange', linestyle='--', label=f'Moyenne: £{train_df["Fare"].mean():.2f}')
            ax.legend()
            ax.set_xlim(0, 300)
            st.pyplot(fig)
            
            st.info(f"""
            **Statistiques du prix:**
            - Minimum: £{train_df['Fare'].min():.2f}
            - Maximum: £{train_df['Fare'].max():.2f}
            - Médiane: £{train_df['Fare'].median():.2f}
            - Moyenne: £{train_df['Fare'].mean():.2f}
            - Distribution très asymétrique (quelques billets très chers)
            """)
        
        elif viz_type == "Matrice de corrélation":
            # Sélectionner les colonnes numériques
            numeric_cols = train_df.select_dtypes(include=[np.number]).columns
            corr_matrix = train_df[numeric_cols].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
            ax.set_title('Matrice de corrélation des variables numériques')
            st.pyplot(fig)
            
            st.info("""
            **Corrélations intéressantes:**
            - Survived ↔ Fare: Corrélation positive (billet cher → meilleure survie)
            - Survived ↔ Pclass: Corrélation négative (classe élevée → meilleure survie)
            - Parch ↔ SibSp: Corrélation positive (famille nombreuse)
            """)
        
        elif viz_type == "Survie par port d'embarquement":
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Taux de survie
            survival_by_embarked = train_df.groupby('Embarked')['Survived'].agg(['sum', 'count', 'mean'])
            axes[0].bar(survival_by_embarked.index, survival_by_embarked['mean'] * 100, color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[0].set_title('Taux de survie par port d\'embarquement')
            axes[0].set_ylabel('Taux de survie (%)')
            axes[0].set_xlabel('Port (C=Cherbourg, Q=Queenstown, S=Southampton)')
            for i, val in enumerate(survival_by_embarked['mean'] * 100):
                axes[0].text(i, val + 2, f'{val:.1f}%', ha='center', fontweight='bold')
            
            # Répartition
            pd.crosstab(train_df['Embarked'], train_df['Survived']).plot(kind='bar', stacked=True, ax=axes[1], color=['#ff6b6b', '#4ecdc4'])
            axes[1].set_title('Répartition survie par port')
            axes[1].set_ylabel('Nombre de passagers')
            axes[1].set_xlabel('Port')
            axes[1].legend(['Décédés', 'Survivants'])
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("""
            **Observations:**
            - Cherbourg (C) a le meilleur taux de survie
            - Southampton (S) a le pire taux
            - Peut être lié à la classe sociale des passagers embarqués à chaque port
            """)

# ============================================================================
# PART B - FEMMES ET ENFANTS D'ABORD
# ============================================================================

elif part == "TITANIC - Part B: Femmes et Enfants":
    st.header("👨‍👩‍👧‍👦 Part B - Les Femmes et les Enfants d'abord")
    
    sub_section = st.selectbox(
        "Choisissez une question:",
        ["B.1 - Survie par Sexe",
         "B.2 - Survie par Âge (Child)",
         "B.3 - Analyse du Biais",
         "B.4 - Analyse Croisée",
         "B.5-7 - Classification Naive Bayes"]
    )
    
    if sub_section == "B.1 - Survie par Sexe":
        st.subheader("Question B.1: Comparaison hommes vs femmes")
        
        stats, commentary = analyze_survival_by_sex(train_df)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.dataframe(stats, width=600)
        
        with col2:
            fig = plot_survival_comparison(train_df, 'Sex', 'Survie par sexe', 'Sexe')
            st.pyplot(fig)
        
        st.info(commentary)
    
    elif sub_section == "B.2 - Survie par Âge (Child)":
        st.subheader("Question B.2: Enfants vs Adultes")
        
        stats, commentary = analyze_survival_by_age_child(train_df)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.dataframe(stats, width=600)
        
        with col2:
            fig = plot_survival_comparison(train_df, 'Child', 'Survie par âge', 'Groupe')
            st.pyplot(fig)
        
        st.info(commentary)
    
    elif sub_section == "B.3 - Analyse du Biais":
        st.subheader("Question B.3: Hypothèse biaisée")
        
        bias_results = analyze_bias_in_child_definition(train_df)
        
        st.warning(bias_results['bias_explanation'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**AVANT correction**")
            stats_before = bias_results['stats_before'][['count', 'sum', 'Taux de survie (%)']].copy()
            stats_before.columns = ['Total', 'Survivants', 'Taux (%)']
            st.dataframe(stats_before)
        
        with col2:
            st.markdown("**APRÈS correction**")
            stats_after = bias_results['stats_after'][['count', 'sum', 'Taux de survie (%)']].copy()
            stats_after.columns = ['Total', 'Survivants', 'Taux (%)']
            st.dataframe(stats_after)
        
        st.success(bias_results['solution'])
    
    elif sub_section == "B.4 - Analyse Croisée":
        st.subheader("Question B.4: Child × Sex")
        
        stats, conclusion = analyze_survival_by_child_and_sex(train_df)
        
        st.dataframe(stats, width=800)
        
        df_clean = train_df[train_df['Age'].notna()].copy()
        df_clean['Child'] = df_clean['Age'].apply(lambda x: 'child' if x < 18 else 'adult')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        stats['Taux de survie (%)'].plot(kind='bar', ax=ax, color=['#ff6b6b', '#4ecdc4', '#95e1d3', '#f38181'])
        ax.set_title('Taux de survie par groupe (Child × Sex)', fontsize=14)
        ax.set_ylabel('Taux de survie (%)')
        ax.grid(axis='y', alpha=0.3)
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f%%')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)
        
        st.success(conclusion)
    
    elif sub_section == "B.5-7 - Classification Naive Bayes":
        st.subheader("Questions B.5-7: Naive Bayes (Child + Sex)")
        
        if st.button("🚀 Entraîner le modèle NB (Child + Sex)", type="primary"):
            with st.spinner("Entraînement en cours..."):
                # Préparer et entraîner
                nb_classifier = TitanicNaiveBayesClassifier(features=['Child', 'Sex'])
                train_cat = convert_to_category(train_df, ['Child', 'Survived'])
                test_cat = convert_to_category(test_df, ['Child', 'Survived'])
                
                X_train, y_train, _ = nb_classifier.prepare_data(train_cat)
                nb_classifier.fit(X_train, y_train)
                
                X_test, y_test, test_clean = nb_classifier.prepare_data(test_cat)
                y_pred = nb_classifier.predict(X_test)
                
                results = evaluate_classifier(y_test, y_pred)
                
                # Stocker
                st.session_state.model_results['NB_ChildSex'] = results
                
                st.success(f"✅ Modèle entraîné! Accuracy: {results['accuracy']:.4f}")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    st.metric("F1-Score (avg)", f"{results['classification_report']['weighted avg']['f1-score']:.4f}")
                
                st.pyplot(results['figure'])

# ============================================================================
# PART C - CLASSE SOCIALE
# ============================================================================

elif part == "TITANIC - Part C: Classe Sociale":
    st.header("💰 Part C - Influence de la Classe Sociale")
    
    sub_section = st.selectbox(
        "Choisissez une question:",
        ["C.1 - Survie par Classe",
         "C.2 - Création de Fare2",
         "C.3 - Test d'Indépendance",
         "C.4 - Survie par Fare2",
         "C.5 - NB avec Pclass et Fare2"]
    )
    
    if sub_section == "C.1 - Survie par Classe":
        st.subheader("Question C.1: Analyse de la survie selon la classe sociale")
        
        # Analyse groupby
        survival_by_class = train_df.groupby('Pclass')['Survived'].agg(['sum', 'count', 'mean'])
        survival_by_class.columns = ['Survivants', 'Total', 'Taux de survie']
        survival_by_class['Taux de survie'] = survival_by_class['Taux de survie'].map('{:.2%}'.format)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Statistiques par classe")
            st.dataframe(survival_by_class, width=500)
            
            # Observations
            rates = train_df.groupby('Pclass')['Survived'].mean()
            st.info(f"""
            **Observations clés:**
            - 1ère classe: {rates[1]*100:.1f}% de survie
            - 2ème classe: {rates[2]*100:.1f}% de survie  
            - 3ème classe: {rates[3]*100:.1f}% de survie
            - La classe sociale a un impact **majeur** sur la survie!
            """)
        
        with col2:
            st.markdown("#### Visualisations")
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Taux de survie
            rates_pct = train_df.groupby('Pclass')['Survived'].mean() * 100
            axes[0].bar(rates_pct.index.astype(str), rates_pct.values, color=['gold', 'silver', '#cd7f32'])
            axes[0].set_title('Taux de survie par classe')
            axes[0].set_ylabel('Taux de survie (%)')
            axes[0].set_xlabel('Classe')
            for i, val in enumerate(rates_pct.values):
                axes[0].text(i, val + 2, f'{val:.1f}%', ha='center', fontweight='bold')
            
            # Répartition
            pd.crosstab(train_df['Pclass'], train_df['Survived']).plot(
                kind='bar', stacked=True, ax=axes[1], color=['#ff6b6b', '#4ecdc4']
            )
            axes[1].set_title('Répartition Survie/Décès par classe')
            axes[1].set_ylabel('Nombre de passagers')
            axes[1].set_xlabel('Classe')
            axes[1].legend(['Décédés', 'Survivants'])
            
            plt.tight_layout()
            st.pyplot(fig)
    
    elif sub_section == "C.2 - Création de Fare2":
        st.subheader("Question C.2: Création de la variable catégorielle Fare2")
        
        st.markdown("""
        **Objectif**: Transformer le prix du billet (variable continue) en catégorie.
        
        **Méthode**: Utilisation des quartiles (Q1, Q2=médiane, Q3)
        - **Très bon marché**: Fare < Q1
        - **Bon marché**: Q1 ≤ Fare < Q2
        - **Cher**: Q2 ≤ Fare < Q3
        - **Très cher**: Fare ≥ Q3
        """)
        
        # Calcul des quartiles
        quartiles = train_df['Fare'].quantile([0.25, 0.5, 0.75])
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Quartiles du prix")
            quartile_df = pd.DataFrame({
                'Quartile': ['Q1 (25%)', 'Q2 (50% - Médiane)', 'Q3 (75%)'],
                'Valeur': [f"£{q:.2f}" for q in quartiles.values]
            })
            st.dataframe(quartile_df, width=400)
            
            st.markdown("#### Distribution de Fare2")
            fare2_counts = train_df['Fare2'].value_counts().sort_index()
            fare2_df = pd.DataFrame({
                'Catégorie': fare2_counts.index,
                'Nombre': fare2_counts.values,
                'Pourcentage': (fare2_counts.values / len(train_df) * 100).round(1)
            })
            st.dataframe(fare2_df, width=500)
        
        with col2:
            st.markdown("#### Visualisation")
            
            fig, axes = plt.subplots(2, 1, figsize=(10, 10))
            
            # Distribution de Fare (continue)
            axes[0].hist(train_df['Fare'], bins=50, color='skyblue', edgecolor='black')
            axes[0].axvline(quartiles[0.25], color='red', linestyle='--', label=f'Q1: £{quartiles[0.25]:.2f}')
            axes[0].axvline(quartiles[0.5], color='orange', linestyle='--', label=f'Q2: £{quartiles[0.5]:.2f}')
            axes[0].axvline(quartiles[0.75], color='green', linestyle='--', label=f'Q3: £{quartiles[0.75]:.2f}')
            axes[0].set_title('Distribution du prix (Fare) avec quartiles')
            axes[0].set_xlabel('Prix (£)')
            axes[0].set_ylabel('Fréquence')
            axes[0].legend()
            axes[0].set_xlim(0, 100)
            
            # Distribution de Fare2 (catégorielle)
            fare2_counts.plot(kind='bar', ax=axes[1], color=['lightcoral', 'lightblue', 'lightgreen', 'gold'])
            axes[1].set_title('Distribution de Fare2 (catégorielle)')
            axes[1].set_xlabel('Catégorie de prix')
            axes[1].set_ylabel('Nombre de passagers')
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            st.pyplot(fig)
        
        st.success("✅ La variable Fare2 a été créée et ajoutée au dataset!")
    
    elif sub_section == "C.3 - Test d'Indépendance":
        st.subheader("Question C.3: Test d'indépendance Chi² entre Fare2 et Survived")
        
        st.markdown("""
        **Hypothèses du test:**
        - **H0** (hypothèse nulle): Fare2 et Survived sont **indépendantes**
        - **H1** (hypothèse alternative): Fare2 et Survived sont **dépendantes**
        
        **Seuil de significativité**: α = 0.05
        """)
        
        # Table de contingence
        contingency_table = pd.crosstab(train_df['Fare2'], train_df['Survived'])
        
        # Test du Chi²
        from scipy.stats import chi2_contingency
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Table de contingence observée")
            contingency_display = contingency_table.copy()
            contingency_display.columns = ['Décédés', 'Survivants']
            st.dataframe(contingency_display, width=400)
            
            st.markdown("#### Résultats du test")
            results_df = pd.DataFrame({
                'Statistique': ['Chi²', 'p-value', 'Degrés de liberté'],
                'Valeur': [f'{chi2:.4f}', f'{p_value:.4e}', dof]
            })
            st.dataframe(results_df, width=450)
            
            if p_value < 0.05:
                st.success(f"""
                ✅ **Conclusion**: On **rejette H0** (p-value = {p_value:.4e} < 0.05)
                
                Les variables Fare2 et Survived sont **statistiquement dépendantes**.
                Le prix du billet a un impact significatif sur la survie!
                """)
            else:
                st.warning(f"""
                ⚠️ **Conclusion**: On **ne peut pas rejeter H0** (p-value = {p_value:.4f} ≥ 0.05)
                
                Pas de preuve statistique de dépendance entre Fare2 et Survived.
                """)
        
        with col2:
            st.markdown("#### Visualisation")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            contingency_display.plot(kind='bar', ax=ax, color=['#ff6b6b', '#4ecdc4'])
            ax.set_title('Survie par catégorie de prix (Fare2)')
            ax.set_ylabel('Nombre de passagers')
            ax.set_xlabel('Catégorie de prix')
            ax.legend(['Décédés', 'Survivants'])
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            st.pyplot(fig)
    
    elif sub_section == "C.4 - Survie par Fare2":
        st.subheader("Question C.4: Taux de survie par catégorie de prix")
        
        survival_by_fare = train_df.groupby('Fare2')['Survived'].agg(['sum', 'count', 'mean'])
        survival_by_fare.columns = ['Survivants', 'Total', 'Taux']
        survival_by_fare['Taux (%)'] = (survival_by_fare['Taux'] * 100).round(1)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Statistiques par catégorie")
            st.dataframe(survival_by_fare[['Survivants', 'Total', 'Taux (%)']], width=500)
            
            st.info(f"""
            **Pattern observé:**
            - Plus le billet est **cher**, plus le taux de survie est **élevé**
            - Forte corrélation entre richesse et survie
            - Reflète l'accès prioritaire aux canots de sauvetage pour les 1ère classe
            """)
        
        with col2:
            st.markdown("#### Taux de survie par catégorie")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            survival_by_fare['Taux (%)'].plot(kind='bar', ax=ax, color=['lightcoral', 'lightblue', 'lightgreen', 'gold'])
            ax.set_title('Taux de survie par catégorie de prix')
            ax.set_ylabel('Taux de survie (%)')
            ax.set_xlabel('Catégorie de prix')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            
            for i, val in enumerate(survival_by_fare['Taux (%)'].values):
                ax.text(i, val + 2, f'{val:.1f}%', ha='center', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
    
    elif sub_section == "C.5 - NB avec Pclass et Fare2":
        st.subheader("Question C.5: Naive Bayes avec Pclass et Fare2")
        
        st.markdown("""
        **Variables utilisées**:
        - **Pclass**: Classe sociale (1, 2, 3)
        - **Fare2**: Catégorie de prix (Très bon marché, Bon marché, Cher, Très cher)
        
        **Objectif**: Comparer avec le modèle Child + Sex (Part B)
        """)
        
        if st.button("🚀 Entraîner le modèle Naive Bayes", type="primary"):
            with st.spinner("Entraînement en cours..."):
                # Entraînement
                nb_classifier = TitanicNaiveBayesClassifier(features=['Pclass', 'Fare2'])
                train_cat = convert_to_category(train_df, ['Pclass', 'Fare2', 'Survived'])
                test_cat = convert_to_category(test_df, ['Pclass', 'Fare2', 'Survived'])
                
                X_train, y_train, _ = nb_classifier.prepare_data(train_cat)
                nb_classifier.fit(X_train, y_train)
                
                X_test, y_test, test_clean = nb_classifier.prepare_data(test_cat)
                y_pred = nb_classifier.predict(X_test)
                
                # Évaluation
                results = evaluate_classifier(y_test, y_pred)
                
                # Sauvegarder
                st.session_state.model_results['NB_ClassFare'] = results
                
                st.success(f"✅ Modèle entraîné! Accuracy: {results['accuracy']:.4f}")
                
                # Métriques
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    st.metric("Precision", f"{results['classification_report']['weighted avg']['precision']:.4f}")
                with col3:
                    st.metric("Recall", f"{results['classification_report']['weighted avg']['recall']:.4f}")
                with col4:
                    st.metric("F1-Score", f"{results['classification_report']['weighted avg']['f1-score']:.4f}")
                
                # Matrice de confusion
                st.pyplot(results['figure'])
                
                # Comparaison
                if 'NB_ChildSex' in st.session_state.model_results:
                    st.markdown("### 📊 Comparaison avec Child + Sex")
                    
                    comp = pd.DataFrame({
                        'Modèle': ['Child + Sex', 'Pclass + Fare2'],
                        'Accuracy': [
                            st.session_state.model_results['NB_ChildSex']['accuracy'],
                            results['accuracy']
                        ]
                    })
                    
                    st.dataframe(comp, width=500)
                    
                    if results['accuracy'] > st.session_state.model_results['NB_ChildSex']['accuracy']:
                        st.success("🎉 Le modèle Pclass + Fare2 performe MIEUX!")
                    elif results['accuracy'] < st.session_state.model_results['NB_ChildSex']['accuracy']:
                        st.warning("⚠️ Le modèle Child + Sex performe mieux.")
                    else:
                        st.info("Les deux modèles ont des performances similaires.")

# ============================================================================
# PART D - MODÈLES AVANCÉS
# ============================================================================

elif part == "TITANIC - Part D: Modèles Avancés":
    st.header("🌳 Part D - Modèles mixtes et arbres de décision")
    
    sub_section = st.selectbox(
        "Choisissez une question:",
        ["D.1 - NB avec toutes les variables",
         "D.2 - Arbre de Décision",
         "D.3 - Arbre avec plus d'attributs"]
    )
    
    if sub_section == "D.1 - NB avec toutes les variables":
        st.subheader("Question D.1: Naive Bayes avec toutes les variables")
        
        st.markdown("""
        Variables utilisées:
        - **Child** (enfant/adulte)
        - **Sex** (homme/femme)
        - **Pclass** (classe sociale)
        - **Fare2** (tranche de tarif)
        """)
        
        if st.button("🚀 Entraîner le modèle NB (Toutes variables)", type="primary"):
            with st.spinner("Entraînement en cours..."):
                nb_classifier = TitanicNaiveBayesClassifier(
                    features=['Child', 'Sex', 'Pclass', 'Fare2']
                )
                train_cat = convert_to_category(train_df, 
                                                ['Child', 'Sex', 'Pclass', 'Fare2', 'Survived'])
                test_cat = convert_to_category(test_df, 
                                               ['Child', 'Sex', 'Pclass', 'Fare2', 'Survived'])
                
                X_train, y_train, _ = nb_classifier.prepare_data(train_cat)
                nb_classifier.fit(X_train, y_train)
                
                X_test, y_test, test_clean = nb_classifier.prepare_data(test_cat)
                y_pred = nb_classifier.predict(X_test)
                
                results = evaluate_classifier(y_test, y_pred)
                
                st.session_state.model_results['NB_All'] = results
                
                st.success(f"✅ Modèle entraîné! Accuracy: {results['accuracy']:.4f}")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    st.metric("Precision", f"{results['classification_report']['weighted avg']['precision']:.4f}")
                with col3:
                    st.metric("Recall", f"{results['classification_report']['weighted avg']['recall']:.4f}")
                with col4:
                    st.metric("F1-Score", f"{results['classification_report']['weighted avg']['f1-score']:.4f}")
                
                st.pyplot(results['figure'])
                
                # Comparaison avec modèles précédents
                if len(st.session_state.model_results) > 1:
                    st.markdown("### 📊 Comparaison avec les modèles précédents")
                    
                    comparison_data = []
                    for name, res in st.session_state.model_results.items():
                        comparison_data.append({
                            'Modèle': name,
                            'Accuracy': res['accuracy'],
                            'F1-Score': res['classification_report']['weighted avg']['f1-score']
                        })
                    
                    comp_df = pd.DataFrame(comparison_data).sort_values('Accuracy', ascending=False)
                    st.dataframe(comp_df, width=700)
                    
                    # Graphique
                    fig, ax = plt.subplots(figsize=(10, 6))
                    comp_df.plot(x='Modèle', y='Accuracy', kind='bar', ax=ax, color='skyblue', legend=False)
                    ax.set_title('Comparaison des Accuracy des modèles Naive Bayes')
                    ax.set_ylabel('Accuracy')
                    ax.grid(axis='y', alpha=0.3)
                    for container in ax.containers:
                        ax.bar_label(container, fmt='%.4f')
                    plt.xticks(rotation=45, ha='right')
                    st.pyplot(fig)
    
    elif sub_section == "D.2 - Arbre de Décision":
        st.subheader("Question D.2: Arbre de Décision")
        
        st.markdown("""
        **Variables utilisées**:
        - Pclass
        - Fare
        - Age
        - Sex
        
        **Note**: Les valeurs manquantes d'Age sont imputées avec la médiane.
        """)
        
        col1, col2 = st.columns(2)
        with col1:
            max_depth = st.slider("Profondeur maximale", 2, 10, 5)
        with col2:
            min_samples_split = st.slider("Min échantillons pour split", 2, 20, 5)
        
        if st.button("🌳 Entraîner l'Arbre de Décision", type="primary"):
            with st.spinner("Entraînement en cours..."):
                # Créer le modèle
                dt_classifier = TitanicDecisionTreeClassifier(
                    features=['Pclass', 'Fare', 'Age', 'Sex'],
                    max_depth=max_depth,
                    min_samples_split=min_samples_split
                )
                
                X_train, y_train, _ = dt_classifier.prepare_data(train_df, handle_missing='median')
                dt_classifier.fit(X_train, y_train)
                
                X_test, y_test, _ = dt_classifier.prepare_data(test_df, handle_missing='median')
                y_pred = dt_classifier.predict(X_test)
                
                results = evaluate_classifier(y_test, y_pred)
                
                st.session_state.model_results['DT_Basic'] = results
                
                st.success(f"✅ Arbre entraîné! Accuracy: {results['accuracy']:.4f}")
                
                # Métriques
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    tree_info = dt_classifier.get_tree_info()
                    st.metric("Profondeur réelle", tree_info['max_depth'])
                with col3:
                    st.metric("Nombre de nœuds", tree_info['n_nodes'])
                with col4:
                    st.metric("Nombre de feuilles", tree_info['n_leaves'])
                
                st.pyplot(results['figure'])
                
                # Visualisation de l'arbre
                st.markdown("### 🌳 Visualisation de l'arbre")
                
                max_depth_display = st.slider("Profondeur d'affichage", 1, max_depth, 3)
                
                tree_fig = dt_classifier.plot_tree_visualization(max_depth_display=max_depth_display)
                st.pyplot(tree_fig)
                
                st.markdown(f"""
                **Commentaire sur la structure:**
                - L'arbre a une profondeur de {tree_info['max_depth']} niveaux
                - Il contient {tree_info['n_nodes']} nœuds au total
                - Il y a {tree_info['n_leaves']} nœuds feuilles (décisions finales)
                - La variable la plus importante en racine influence fortement la classification
                """)
                
                # Feature importance
                st.markdown("### 📊 Importance des features")
                
                importance_df = dt_classifier.get_feature_importance()
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.dataframe(importance_df, width=400)
                
                with col2:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    importance_df.plot(x='Feature', y='Importance', kind='barh', ax=ax, color='coral', legend=False)
                    ax.set_title('Importance des features')
                    ax.set_xlabel('Importance')
                    ax.grid(axis='x', alpha=0.3)
                    st.pyplot(fig)
    
    elif sub_section == "D.3 - Arbre avec plus d'attributs":
        st.subheader("Question D.3: Arbre avec attributs supplémentaires")
        
        st.markdown("""
        **Attributs supplémentaires à tester**:
        - Embarked (port d'embarquement)
        - SibSp (frères/sœurs/époux)
        - Parch (parents/enfants)
        - Cabin_Deck (pont de cabine)
        - FamilySize (taille de la famille)
        - IsAlone (seul ou en famille)
        """)
        
        # Sélection des features
        available_features = ['Pclass', 'Fare', 'Age', 'Sex', 'Embarked', 
                            'SibSp', 'Parch', 'Cabin_Deck', 'FamilySize', 'IsAlone']
        
        selected_features = st.multiselect(
            "Sélectionnez les features:",
            available_features,
            default=['Pclass', 'Fare', 'Age', 'Sex', 'Embarked', 'SibSp', 'Parch']
        )
        
        col1, col2 = st.columns(2)
        with col1:
            max_depth = st.slider("Profondeur maximale de l'arbre", 2, 15, 6, key='d3_depth')
        with col2:
            min_samples_split = st.slider("Min échantillons pour split", 2, 30, 10, key='d3_split')
        
        if len(selected_features) > 0 and st.button("🌳 Entraîner l'Arbre Avancé", type="primary"):
            with st.spinner("Préparation et entraînement..."):
                # Préparer les données
                train_prep = prepare_data_with_all_features(train_df)
                test_prep = prepare_data_with_all_features(test_df)
                
                # Créer le modèle
                dt_advanced = TitanicDecisionTreeClassifier(
                    features=selected_features,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split
                )
                
                X_train, y_train, _ = dt_advanced.prepare_data(train_prep, handle_missing='median')
                dt_advanced.fit(X_train, y_train)
                
                X_test, y_test, _ = dt_advanced.prepare_data(test_prep, handle_missing='median')
                y_pred = dt_advanced.predict(X_test)
                
                results = evaluate_classifier(y_test, y_pred)
                
                st.session_state.model_results['DT_Advanced'] = results
                
                st.success(f"✅ Arbre avancé entraîné! Accuracy: {results['accuracy']:.4f}")
                
                # Métriques
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    tree_info = dt_advanced.get_tree_info()
                    st.metric("Profondeur", tree_info['max_depth'])
                with col3:
                    st.metric("Nœuds", tree_info['n_nodes'])
                with col4:
                    st.metric("Feuilles", tree_info['n_leaves'])
                
                st.pyplot(results['figure'])
                
                # Feature importance
                st.markdown("### 📊 Importance des features")
                
                importance_df = dt_advanced.get_feature_importance()
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.dataframe(importance_df, width=400)
                
                with col2:
                    fig, ax = plt.subplots(figsize=(10, 8))
                    importance_df.plot(x='Feature', y='Importance', kind='barh', 
                                      ax=ax, color='teal', legend=False)
                    ax.set_title('Importance des features')
                    ax.set_xlabel('Importance')
                    ax.grid(axis='x', alpha=0.3)
                    st.pyplot(fig)
                
                # Visualisation
                st.markdown("### 🌳 Visualisation de l'arbre")
                max_depth_display = st.slider("Profondeur d'affichage", 1, min(5, max_depth), 3, key='d3_display')
                tree_fig = dt_advanced.plot_tree_visualization(max_depth_display=max_depth_display, figsize=(25, 12))
                st.pyplot(tree_fig)
                
                # Comparaison
                if 'DT_Basic' in st.session_state.model_results:
                    st.markdown("### 📊 Comparaison avec l'arbre basique")
                    
                    comp = pd.DataFrame({
                        'Modèle': ['Arbre Basique', 'Arbre Avancé'],
                        'Accuracy': [
                            st.session_state.model_results['DT_Basic']['accuracy'],
                            results['accuracy']
                        ],
                        'Features': [4, len(selected_features)]
                    })
                    
                    st.dataframe(comp, width=600)
                    
                    if results['accuracy'] > st.session_state.model_results['DT_Basic']['accuracy']:
                        st.success("🎉 L'arbre avancé performe MIEUX!")
                    else:
                        st.warning("L'arbre basique reste meilleur ou équivalent.")

# ============================================================================
# TITANIC - COMPARAISON FINALE
# ============================================================================

elif part == "TITANIC - 📊 Comparaison Finale":
    st.header("📊 Comparaison Finale de tous les Modèles")
    
    if len(st.session_state.model_results) == 0:
        st.warning("⚠️ Aucun modèle n'a encore été entraîné. Veuillez entraîner des modèles dans les autres sections.")
    else:
        st.success(f"✅ {len(st.session_state.model_results)} modèle(s) disponible(s) pour comparaison")
        
        # Créer le tableau de comparaison
        comparison_df = compare_models_performance(st.session_state.model_results)
        
        st.markdown("### 📋 Tableau de comparaison")
        st.dataframe(comparison_df, width=1000)
        
        # Graphiques de comparaison
        st.markdown("### 📈 Visualisations comparatives")
        
        fig = plot_models_comparison(comparison_df)
        st.pyplot(fig)
        
        # Meilleur modèle
        best_model = comparison_df.iloc[0]
        
        st.markdown("### 🏆 Meilleur Modèle")
        st.success(f"""
        **Modèle gagnant**: {best_model['Modèle']}
        
        - **Accuracy**: {best_model['Accuracy']:.4f}
        - **Precision**: {best_model['Precision (avg)']:.4f}
        - **Recall**: {best_model['Recall (avg)']:.4f}
        - **F1-Score**: {best_model['F1-Score (avg)']:.4f}
        """)
        
        # Analyse détaillée
        st.markdown("### 💡 Analyse des résultats")
        
        st.info("""
        **Observations générales**:
        
        1. **Naive Bayes**: Simple et rapide, performant avec des features catégorielles
           - Meilleur avec Child + Sex (facteurs biologiques)
           - Bon avec Pclass + Fare2 (facteurs socio-économiques)
           - Excellent avec toutes les variables combinées
        
        2. **Arbres de Décision**: Plus flexibles, capturent des relations non-linéaires
           - Peuvent sur-apprendre si trop profonds
           - L'importance des features aide à comprendre les décisions
           - Performance s'améliore avec plus de features pertinentes
        
        3. **Facteurs de survie les plus importants**:
           - Sexe (femmes prioritaires)
           - Classe sociale (1ère classe privilégiée)
           - Âge (enfants protégés)
           - Prix du billet (corrélé à la classe)
        """)
        
        # Export des résultats
        st.markdown("### 💾 Export des résultats")
        
        csv = comparison_df.to_csv(index=False)
        st.download_button(
            label="📥 Télécharger la comparaison (CSV)",
            data=csv,
            file_name="tp3_models_comparison.csv",
            mime="text/csv"
        )

# ============================================================================
# HEART DISEASE - PART A: ANALYSE & FACTEURS
# ============================================================================

elif part == "❤️ HEART - Part A: Analyse & Facteurs":
    st.header("❤️ Part II - Heart Disease: Analyse Préliminaire")
    
    if not heart_data_available:
        st.error("❌ Le fichier 'heart-disease-UCI.csv' n'a pas été trouvé dans le répertoire!")
        st.info("Veuillez placer le fichier dans le même dossier que l'application.")
    else:
        sub_section = st.selectbox(
            "Choisissez une section:",
            ["A.1 - Chargement et données manquantes",
             "A.2 - Distribution de la maladie",
             "A.3 - Split Train/Test",
             "B.1 - Taux par sexe",
             "B.2 - Groupes d'âge",
             "B.3 - Taux par âge",
             "B.4 - Analyse croisée Sexe × Âge"]
        )
        
        if sub_section == "A.1 - Chargement et données manquantes":
            st.subheader("Question A.1: Données manquantes")
            
            st.write(f"**Taille du dataset**: {len(heart_df_full)} patients")
            st.write(f"**Nombre de variables**: {len(heart_df_full.columns)}")
            
            # Aperçu
            st.markdown("#### Aperçu des données")
            st.dataframe(heart_df_full.head(10))
            
            # Analyse des données manquantes
            missing_results = analyze_missing_data(heart_df_full)
            
            st.markdown("#### Analyse des données manquantes")
            st.dataframe(missing_results['missing_df'], width=700)
            
            st.info(missing_results['commentary'])
            
            # Description statistique
            st.markdown("#### Description statistique")
            st.dataframe(heart_df_full.describe())
        
        elif sub_section == "A.2 - Distribution de la maladie":
            st.subheader("Question A.2: Distribution de la variable cible")
            
            target_results = analyze_target_distribution(heart_df_full)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.dataframe(target_results['stats_df'], width=500)
                
                st.metric("Ratio d'équilibre", f"{target_results['balance_ratio']:.2f}")
            
            with col2:
                # Graphiques
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                # Bar plot
                axes[0].bar(['Pas de maladie', 'Maladie'], 
                           target_results['distribution'].values,
                           color=['#4ecdc4', '#ff6b6b'])
                axes[0].set_title('Nombre de patients')
                axes[0].set_ylabel('Nombre')
                for i, v in enumerate(target_results['distribution'].values):
                    axes[0].text(i, v + 2, str(v), ha='center', fontweight='bold')
                
                # Pie chart
                axes[1].pie(target_results['distribution'].values,
                           labels=['Pas de maladie', 'Maladie'],
                           autopct='%1.1f%%',
                           colors=['#4ecdc4', '#ff6b6b'],
                           startangle=90)
                axes[1].set_title('Proportion')
                
                st.pyplot(fig)
            
            st.info(target_results['commentary'])
        
        elif sub_section == "A.3 - Split Train/Test":
            st.subheader("Question A.3: Séparation Train/Test (80/20)")
            
            test_size_pct = st.slider("Taille du test set (%)", 10, 40, 20)
            test_size = test_size_pct / 100
            
            if st.button("🔄 Créer le split Train/Test"):
                X_train, X_test, y_train, y_test, train_df_heart, test_df_heart = split_heart_disease_data(
                    heart_df_full, test_size=test_size
                )
                
                # Sauvegarder dans session_state
                st.session_state.heart_train_test_split = {
                    'X_train': X_train,
                    'X_test': X_test,
                    'y_train': y_train,
                    'y_test': y_test,
                    'train_df': train_df_heart,
                    'test_df': test_df_heart
                }
                
                st.success("✅ Split créé avec succès!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total patients", len(heart_df_full))
                with col2:
                    st.metric("Train set", len(train_df_heart))
                with col3:
                    st.metric("Test set", len(test_df_heart))
                
                # Distribution dans chaque set
                st.markdown("#### Distribution de target dans chaque set")
                
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                # Train
                train_dist = train_df_heart['target'].value_counts()
                axes[0].bar(['Pas de maladie', 'Maladie'], train_dist.values,
                           color=['#4ecdc4', '#ff6b6b'])
                axes[0].set_title(f'Train Set (n={len(train_df_heart)})')
                axes[0].set_ylabel('Nombre')
                for i, v in enumerate(train_dist.values):
                    axes[0].text(i, v + 1, f"{v}\n({v/len(train_df_heart)*100:.1f}%)", 
                                ha='center', fontweight='bold')
                
                # Test
                test_dist = test_df_heart['target'].value_counts()
                axes[1].bar(['Pas de maladie', 'Maladie'], test_dist.values,
                           color=['#4ecdc4', '#ff6b6b'])
                axes[1].set_title(f'Test Set (n={len(test_df_heart)})')
                axes[1].set_ylabel('Nombre')
                for i, v in enumerate(test_dist.values):
                    axes[1].text(i, v + 0.5, f"{v}\n({v/len(test_df_heart)*100:.1f}%)", 
                                ha='center', fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            if st.session_state.heart_train_test_split is not None:
                st.info("✅ Split déjà créé et disponible pour la modélisation!")
        
        elif sub_section == "B.1 - Taux par sexe":
            st.subheader("Question B.1: Taux de maladie par sexe")
            
            stats, commentary = analyze_disease_by_sex(heart_df_full)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.dataframe(stats, width=600)
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 6))
                stats['Taux de maladie (%)'].plot(kind='bar', ax=ax, color=['#ff6b6b', '#4ecdc4'])
                ax.set_title('Taux de maladie cardiaque par sexe')
                ax.set_ylabel('Taux de maladie (%)')
                ax.set_xlabel('Sexe')
                ax.grid(axis='y', alpha=0.3)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
                for container in ax.containers:
                    ax.bar_label(container, fmt='%.1f%%')
                st.pyplot(fig)
            
            st.info(commentary)
        
        elif sub_section == "B.2 - Groupes d'âge":
            st.subheader("Question B.2: Création des groupes d'âge")
            
            st.code("""
# Créer les groupes d'âge avec pd.cut()
df['AgeGroup'] = pd.cut(
    df['age'],
    bins=[0, 40, 55, 100],
    labels=['Moins de 40', '40-55', 'Plus de 55']
)
            """, language='python')
            
            st.write("**Distribution des groupes d'âge:**")
            age_dist = heart_df_full['AgeGroup'].value_counts().sort_index()
            st.dataframe(pd.DataFrame({
                'Groupe': age_dist.index,
                'Nombre de patients': age_dist.values,
                'Pourcentage': (age_dist.values / len(heart_df_full) * 100).round(1)
            }))
            
            # Visualisation
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Histogramme de l'âge
            heart_df_full['age'].hist(bins=30, ax=axes[0], color='skyblue', edgecolor='black')
            axes[0].axvline(x=40, color='red', linestyle='--', linewidth=2, label='Seuils')
            axes[0].axvline(x=55, color='red', linestyle='--', linewidth=2)
            axes[0].set_xlabel('Âge')
            axes[0].set_ylabel('Fréquence')
            axes[0].set_title('Distribution de l\'âge avec seuils')
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            
            # Countplot des groupes
            age_dist.plot(kind='bar', ax=axes[1], color='coral')
            axes[1].set_title('Distribution des groupes d\'âge')
            axes[1].set_ylabel('Nombre de patients')
            axes[1].set_xlabel('Groupe d\'âge')
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
            axes[1].grid(axis='y', alpha=0.3)
            for container in axes[1].containers:
                axes[1].bar_label(container)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        elif sub_section == "B.3 - Taux par âge":
            st.subheader("Question B.3: Taux de maladie par groupe d'âge")
            
            stats, commentary = analyze_disease_by_age_group(heart_df_full)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.dataframe(stats, width=600)
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 6))
                stats['Taux de maladie (%)'].plot(kind='bar', ax=ax, color='teal')
                ax.set_title('Taux de maladie par groupe d\'âge')
                ax.set_ylabel('Taux de maladie (%)')
                ax.set_xlabel('Groupe d\'âge')
                ax.grid(axis='y', alpha=0.3)
                ax.axhline(y=heart_df_full['target'].mean() * 100, 
                          color='red', linestyle='--', label='Moyenne globale')
                ax.legend()
                for container in ax.containers:
                    ax.bar_label(container, fmt='%.1f%%')
                plt.xticks(rotation=45, ha='right')
                st.pyplot(fig)
            
            st.info(commentary)
        
        elif sub_section == "B.4 - Analyse croisée Sexe × Âge":
            st.subheader("Question B.4: Taux de maladie Sexe × Âge")
            
            stats, commentary = analyze_disease_by_sex_and_age(heart_df_full)
            
            st.dataframe(stats, width=800)
            
            # Visualisations
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Heatmap
            pivot = heart_df_full.pivot_table(
                values='target', 
                index='AgeGroup', 
                columns='sex', 
                aggfunc='mean'
            ) * 100
            pivot.columns = ['Femme', 'Homme']
            
            sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[0],
                       cbar_kws={'label': 'Taux de maladie (%)'})
            axes[0].set_title('Heatmap: Taux de maladie (%)')
            axes[0].set_ylabel('Groupe d\'âge')
            axes[0].set_xlabel('Sexe')
            
            # Grouped bar chart
            grouped = heart_df_full.groupby(['AgeGroup', 'sex'])['target'].mean() * 100
            grouped.unstack().plot(kind='bar', ax=axes[1], color=['#ff6b6b', '#4ecdc4'])
            axes[1].set_title('Taux de maladie par âge et sexe')
            axes[1].set_ylabel('Taux de maladie (%)')
            axes[1].set_xlabel('Groupe d\'âge')
            axes[1].legend(['Femme', 'Homme'])
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.success(commentary)

# ============================================================================
# HEART DISEASE - PART B: CHOLESTÉROL & NAIVE BAYES
# ============================================================================

elif part == "❤️ HEART - Part B: Cholestérol":
    st.header("❤️ Part II - Heart Disease: Cholestérol & Naive Bayes")
    
    if not heart_data_available:
        st.error("❌ Le fichier 'heart-disease-UCI.csv' n'a pas été trouvé!")
    else:
        sub_section = st.selectbox(
            "Choisissez une section:",
            ["C.1 - Taux par type de douleur thoracique",
             "C.2 - Catégories de cholestérol",
             "C.3 - Naive Bayes: Entraînement",
             "C.4 - Naive Bayes: Évaluation"]
        )
        
        if sub_section == "C.1 - Taux par type de douleur thoracique":
            st.subheader("Question C.1: Taux de maladie par type de douleur (cp)")
            
            stats, commentary = analyze_disease_by_cp(heart_df_full)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.dataframe(stats, width=600)
                
                # Légende des types
                st.markdown("""
                **Légende des types de douleur thoracique (cp):**
                - 0: Asymptomatique
                - 1: Angine typique
                - 2: Angine atypique
                - 3: Douleur non angineuse
                """)
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 6))
                stats['Taux de maladie (%)'].plot(kind='bar', ax=ax, color='coral')
                ax.set_title('Taux de maladie par type de douleur thoracique')
                ax.set_ylabel('Taux de maladie (%)')
                ax.set_xlabel('Type de douleur (cp)')
                ax.grid(axis='y', alpha=0.3)
                ax.axhline(y=heart_df_full['target'].mean() * 100,
                          color='red', linestyle='--', label='Moyenne globale')
                ax.legend()
                for container in ax.containers:
                    ax.bar_label(container, fmt='%.1f%%')
                st.pyplot(fig)
            
            st.info(commentary)
        
        elif sub_section == "C.2 - Catégories de cholestérol":
            st.subheader("Question C.2: Création des catégories de cholestérol")
            
            st.code("""
# Créer les catégories de cholestérol
df['CholesterolRange'] = pd.cut(
    df['chol'],
    bins=[0, 200, 240, np.inf],
    labels=['<200 (Normal)', '200-240 (Limite)', '240+ (Élevé)']
)
            """, language='python')
            
            st.write("**Distribution des catégories de cholestérol:**")
            chol_dist = heart_df_full['CholesterolRange'].value_counts().sort_index()
            st.dataframe(pd.DataFrame({
                'Catégorie': chol_dist.index,
                'Nombre de patients': chol_dist.values,
                'Pourcentage': (chol_dist.values / len(heart_df_full) * 100).round(1)
            }))
            
            # Taux de maladie par catégorie
            st.write("**Taux de maladie par catégorie de cholestérol:**")
            chol_target = heart_df_full.groupby('CholesterolRange')['target'].agg([
                ('Nombre total', 'count'),
                ('Nombre malades', 'sum'),
                ('Taux de maladie (%)', lambda x: x.mean() * 100)
            ])
            st.dataframe(chol_target)
            
            # Visualisations
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Distribution du cholestérol avec seuils
            heart_df_full['chol'].hist(bins=30, ax=axes[0], color='lightblue', edgecolor='black')
            axes[0].axvline(x=200, color='orange', linestyle='--', linewidth=2, label='Seuils')
            axes[0].axvline(x=240, color='red', linestyle='--', linewidth=2)
            axes[0].set_xlabel('Cholestérol (mg/dL)')
            axes[0].set_ylabel('Fréquence')
            axes[0].set_title('Distribution du cholestérol avec seuils')
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            
            # Taux de maladie par catégorie
            chol_target['Taux de maladie (%)'].plot(kind='bar', ax=axes[1], color='salmon')
            axes[1].set_title('Taux de maladie par catégorie de cholestérol')
            axes[1].set_ylabel('Taux de maladie (%)')
            axes[1].set_xlabel('Catégorie de cholestérol')
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
            for container in axes[1].containers:
                axes[1].bar_label(container, fmt='%.1f%%')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("""
            📊 **Observations:**
            - La catégorie de cholestérol semble avoir un impact sur la prévalence de maladie cardiaque
            - Ces catégories seront utiles pour le modèle Naive Bayes
            """)
        
        elif sub_section == "C.3 - Naive Bayes: Entraînement":
            st.subheader("Question C.3: Entraînement Naive Bayes avec Sexe, Âge et Cholestérol")
            
            # Vérifier si split existe
            if st.session_state.heart_train_test_split is None:
                st.warning("⚠️ Vous devez d'abord créer le split Train/Test dans la Part A!")
                st.info("Allez dans 'Part A: Question A.3' pour créer le split.")
            else:
                # Entraîner le modèle
                features = st.multiselect(
                    "Sélectionnez les features (catégorielles):",
                    ['sex', 'AgeGroup', 'CholesterolRange', 'cp'],
                    default=['sex', 'AgeGroup', 'CholesterolRange']
                )
                
                if st.button("🚀 Entraîner Naive Bayes Catégoriel"):
                    with st.spinner("Entraînement en cours..."):
                        # Récupérer les données
                        train_df_heart = st.session_state.heart_train_test_split['train_df']
                        test_df_heart = st.session_state.heart_train_test_split['test_df']
                        
                        # Créer et entraîner le modèle
                        nb_model = HeartDiseaseNaiveBayesClassifier(categorical_features=features)
                        X_train, y_train = nb_model.prepare_data(train_df_heart)
                        nb_model.fit(X_train, y_train)
                        
                        # Évaluation
                        X_test, y_test = nb_model.prepare_data(test_df_heart)
                        results = nb_model.evaluate(X_test, y_test)
                        
                        # Extraire les métriques du rapport de classification
                        report = results['classification_report']
                        precision = report['Maladie']['precision']
                        recall = report['Maladie']['recall']
                        f1_score = report['Maladie']['f1-score']
                        
                        # Enrichir results avec les métriques extraites
                        results['precision'] = precision
                        results['recall'] = recall
                        results['f1_score'] = f1_score
                        
                        # Sauvegarder dans session_state
                        st.session_state.heart_model_results['NB_CatSexAgeChol'] = {
                            'model': nb_model,
                            'results': results,
                            'features': features,
                            'name': f"Naive Bayes ({'+'.join(features)})"
                        }
                        
                        st.success("✅ Modèle entraîné avec succès!")
                        
                        # Afficher les résultats
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Accuracy", f"{results['accuracy']:.4f}")
                        with col2:
                            st.metric("Précision", f"{precision:.4f}")
                        with col3:
                            st.metric("Rappel", f"{recall:.4f}")
                        
                        st.metric("Score F1", f"{f1_score:.4f}")
                        
                        # Matrice de confusion
                        st.markdown("#### Matrice de confusion")
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', 
                                   cmap='Blues', ax=ax,
                                   xticklabels=['Pas de maladie', 'Maladie'],
                                   yticklabels=['Pas de maladie', 'Maladie'])
                        ax.set_ylabel('Vrai')
                        ax.set_xlabel('Prédit')
                        ax.set_title('Matrice de Confusion')
                        st.pyplot(fig)
                        
                        # Rapport de classification
                        st.markdown("#### Rapport de classification")
                        from sklearn.metrics import classification_report as clf_report_str
                        report_str = clf_report_str(y_test, results['predictions'],
                                                    target_names=['Pas de maladie', 'Maladie'])
                        st.text(report_str)
                        
                        # Probabilités a priori
                        st.markdown("#### Probabilités a priori des classes")
                        prior_probs = nb_model.get_class_priors()
                        st.write(f"P(target=0) = {prior_probs[0]:.4f}")
                        st.write(f"P(target=1) = {prior_probs[1]:.4f}")
        
        elif sub_section == "C.4 - Naive Bayes: Évaluation":
            st.subheader("Question C.4: Évaluation du modèle Naive Bayes")
            
            if 'NB_CatSexAgeChol' not in st.session_state.heart_model_results:
                st.warning("⚠️ Vous devez d'abord entraîner le modèle dans la Question C.3!")
            else:
                model_data = st.session_state.heart_model_results['NB_CatSexAgeChol']
                results = model_data['results']
                features = model_data['features']
                
                st.markdown(f"**Features utilisées:** {', '.join(features)}")
                
                # Métriques principales
                st.markdown("### 📊 Métriques de performance")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.4f}")
                with col2:
                    st.metric("Précision", f"{results['precision']:.4f}")
                with col3:
                    st.metric("Rappel", f"{results['recall']:.4f}")
                with col4:
                    st.metric("F1-Score", f"{results['f1_score']:.4f}")
                
                # Visualisation complète
                fig = visualize_evaluation_results(results, f"Naive Bayes ({'+'.join(features)})")
                st.pyplot(fig)
                
                # Interprétation
                st.markdown("### 💡 Interprétation")
                
                accuracy = results['accuracy']
                if accuracy > 0.80:
                    perf = "excellente"
                    emoji = "🎯"
                elif accuracy > 0.70:
                    perf = "bonne"
                    emoji = "✅"
                elif accuracy > 0.60:
                    perf = "moyenne"
                    emoji = "⚠️"
                else:
                    perf = "faible"
                    emoji = "❌"
                
                st.info(f"""
                {emoji} **Performance {perf}**
                
                Le modèle Naive Bayes avec les features {', '.join(features)} obtient une accuracy de **{accuracy:.2%}**.
                
                - **Précision ({results['precision']:.2%})**: Sur les patients prédits malades, {results['precision']:.1%} le sont vraiment
                - **Rappel ({results['recall']:.2%})**: Sur les vrais malades, le modèle en détecte {results['recall']:.1%}
                - **F1-Score ({results['f1_score']:.4f})**: Compromis entre précision et rappel
                
                Le modèle catégoriel utilise les probabilités conditionnelles pour chaque valeur des features catégorielles.
                """)

# ============================================================================
# HEART DISEASE - PART C: MODÈLES ML & DECISION TREE
# ============================================================================

elif part == "❤️ HEART - Part C: Modèles ML":
    st.header("❤️ Part II - Heart Disease: Modèles ML Avancés")
    
    if not heart_data_available:
        st.error("❌ Le fichier 'heart-disease-UCI.csv' n'a pas été trouvé!")
    else:
        sub_section = st.selectbox(
            "Choisissez une section:",
            ["D.1 - Normalisation des données",
             "D.2 - Decision Tree: Entraînement",
             "D.3 - Decision Tree: Visualisation",
             "D.4 - Comparaison de tous les modèles"]
        )
        
        if sub_section == "D.1 - Normalisation des données":
            st.subheader("Question D.1: Normalisation avec StandardScaler")
            
            st.code("""
from sklearn.preprocessing import StandardScaler

# Normaliser les features numériques
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
            """, language='python')
            
            # Exemple avec des features numériques
            numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
            
            st.write("**Features numériques à normaliser:**")
            st.write(", ".join(numeric_features))
            
            # Afficher statistiques avant/après normalisation
            st.markdown("#### Exemple: Statistiques avant normalisation")
            st.dataframe(heart_df_full[numeric_features].describe())
            
            # Normaliser pour l'exemple
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            normalized = scaler.fit_transform(heart_df_full[numeric_features])
            normalized_df = pd.DataFrame(normalized, columns=numeric_features)
            
            st.markdown("#### Exemple: Statistiques après normalisation")
            st.dataframe(normalized_df.describe())
            
            # Visualisation
            fig, axes = plt.subplots(2, len(numeric_features), figsize=(16, 8))
            
            for i, col in enumerate(numeric_features):
                # Avant
                axes[0, i].hist(heart_df_full[col], bins=20, color='skyblue', edgecolor='black')
                axes[0, i].set_title(f'{col}\n(original)')
                axes[0, i].set_ylabel('Fréquence')
                
                # Après
                axes[1, i].hist(normalized_df[col], bins=20, color='coral', edgecolor='black')
                axes[1, i].set_title(f'{col}\n(normalisé)')
                axes[1, i].set_ylabel('Fréquence')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("""
            📊 **Pourquoi normaliser?**
            
            - **Échelles différentes**: Les features ont des échelles très différentes (age: 20-80, chol: 100-500)
            - **Importance égale**: La normalisation donne un poids égal à chaque feature
            - **Convergence**: Améliore la convergence de certains algorithmes
            - **StandardScaler**: Moyenne = 0, Écart-type = 1
            
            ⚠️ **Important**: On fait `fit_transform` sur le train, `transform` uniquement sur le test!
            """)
        
        elif sub_section == "D.2 - Decision Tree: Entraînement":
            st.subheader("Question D.2: Arbre de décision avec toutes les features")
            
            # Vérifier si split existe
            if st.session_state.heart_train_test_split is None:
                st.warning("⚠️ Vous devez d'abord créer le split Train/Test dans la Part A!")
            else:
                # Paramètres de l'arbre
                col1, col2 = st.columns(2)
                with col1:
                    max_depth = st.slider("Profondeur maximale", 2, 20, 5)
                with col2:
                    min_samples_split = st.slider("Min samples split", 2, 20, 5)
                
                if st.button("🌳 Entraîner Decision Tree"):
                    with st.spinner("Entraînement en cours..."):
                        # Récupérer les données
                        train_df_heart = st.session_state.heart_train_test_split['train_df']
                        test_df_heart = st.session_state.heart_train_test_split['test_df']
                        
                        # Définir les features
                        numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
                        categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
                        
                        # Créer et entraîner le modèle
                        dt_model = HeartDiseaseDecisionTreeClassifier(
                            numerical_features=numerical_features,
                            categorical_features=categorical_features,
                            max_depth=max_depth,
                            min_samples_split=min_samples_split
                        )
                        
                        # Préparer et entraîner
                        X_train, y_train = dt_model.prepare_data(train_df_heart, fit_scaler=True)
                        dt_model.fit(X_train, y_train)
                        
                        # Évaluer
                        X_test, y_test = dt_model.prepare_data(test_df_heart, fit_scaler=False)
                        results = dt_model.evaluate(X_test, y_test)
                        
                        # Extraire les métriques du rapport de classification
                        report = results['classification_report']
                        precision = report['Maladie']['precision']
                        recall = report['Maladie']['recall']
                        f1_score = report['Maladie']['f1-score']
                        
                        # Enrichir results avec les métriques extraites
                        results['precision'] = precision
                        results['recall'] = recall
                        results['f1_score'] = f1_score
                        
                        # Sauvegarder dans session_state
                        st.session_state.heart_model_results['DecisionTree'] = {
                            'model': dt_model,
                            'results': results,
                            'params': {
                                'max_depth': max_depth,
                                'min_samples_split': min_samples_split
                            },
                            'name': f"Decision Tree (depth={max_depth})"
                        }
                        
                        st.success("✅ Modèle entraîné avec succès!")
                        
                        # Afficher les résultats
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Accuracy", f"{results['accuracy']:.4f}")
                        with col2:
                            st.metric("Précision", f"{precision:.4f}")
                        with col3:
                            st.metric("Rappel", f"{recall:.4f}")
                        with col4:
                            st.metric("F1-Score", f"{f1_score:.4f}")
                        
                        # Visualisation
                        fig = visualize_evaluation_results(results, f"Decision Tree (depth={max_depth})")
                        st.pyplot(fig)
                        
                        # Features importance
                        st.markdown("#### Importance des features")
                        importance_df = dt_model.get_feature_importance()
                        
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.dataframe(importance_df.head(10), width=500)
                        with col2:
                            fig, ax = plt.subplots(figsize=(10, 6))
                            top_10 = importance_df.head(10)
                            ax.barh(range(len(top_10)), top_10['Importance'], color='teal')
                            ax.set_yticks(range(len(top_10)))
                            ax.set_yticklabels(top_10['Feature'])
                            ax.set_xlabel('Importance')
                            ax.set_title('Top 10 Features les plus importantes')
                            ax.invert_yaxis()
                            st.pyplot(fig)
        
        elif sub_section == "D.3 - Decision Tree: Visualisation":
            st.subheader("Question D.3: Visualisation de l'arbre de décision")
            
            if 'DecisionTree' not in st.session_state.heart_model_results:
                st.warning("⚠️ Vous devez d'abord entraîner l'arbre dans la Question D.2!")
            else:
                model_data = st.session_state.heart_model_results['DecisionTree']
                dt_model = model_data['model']
                params = model_data['params']
                
                st.write(f"**Paramètres:** max_depth={params['max_depth']}, "
                        f"min_samples_split={params['min_samples_split']}")
                
                # Visualiser l'arbre
                st.markdown("#### Visualisation de l'arbre")
                max_depth_viz = st.slider("Profondeur de visualisation", 1, params['max_depth'], 
                                         min(3, params['max_depth']))
                
                fig = dt_model.visualize_tree(max_depth=max_depth_viz)
                st.pyplot(fig)
                
                st.info("""
                🌳 **Lecture de l'arbre:**
                - Chaque nœud montre la feature et le seuil de décision
                - La couleur indique la classe prédite (bleu = pas de maladie, rouge = maladie)
                - L'intensité de la couleur indique la pureté du nœud
                - Les feuilles sont les décisions finales
                """)
                
                # Statistiques de l'arbre
                st.markdown("#### Statistiques de l'arbre")
                tree = dt_model.classifier.tree_
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Nombre de nœuds", tree.node_count)
                with col2:
                    st.metric("Nombre de feuilles", tree.n_leaves)
                with col3:
                    st.metric("Profondeur réelle", tree.max_depth)
        
        elif sub_section == "D.4 - Comparaison de tous les modèles":
            st.subheader("Question D.4: Comparaison des modèles Heart Disease")
            
            if len(st.session_state.heart_model_results) == 0:
                st.warning("⚠️ Aucun modèle entraîné! Entraînez au moins un modèle.")
            else:
                st.markdown("### 📊 Comparaison de tous les modèles Heart Disease")
                
                # Créer un DataFrame de comparaison
                comparison_data = []
                for model_key, model_data in st.session_state.heart_model_results.items():
                    results = model_data['results']
                    comparison_data.append({
                        'Modèle': model_data['name'],
                        'Accuracy': results['accuracy'],
                        'Précision': results['precision'],
                        'Rappel': results['recall'],
                        'F1-Score': results['f1_score']
                    })
                
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
                
                # Afficher le tableau
                st.dataframe(comparison_df.style.highlight_max(axis=0, subset=['Accuracy', 'Précision', 'Rappel', 'F1-Score']), 
                            width=900)
                
                # Graphiques de comparaison
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                
                metrics = ['Accuracy', 'Précision', 'Rappel', 'F1-Score']
                colors = ['#4ecdc4', '#ff6b6b', '#f9ca24', '#6c5ce7']
                
                for idx, (metric, color) in enumerate(zip(metrics, colors)):
                    ax = axes[idx // 2, idx % 2]
                    comparison_df.plot(x='Modèle', y=metric, kind='bar', ax=ax, 
                                      color=color, legend=False)
                    ax.set_title(f'{metric} par modèle')
                    ax.set_ylabel(metric)
                    ax.set_xlabel('')
                    ax.grid(axis='y', alpha=0.3)
                    ax.set_ylim([0, 1])
                    for container in ax.containers:
                        ax.bar_label(container, fmt='%.3f')
                    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Meilleur modèle
                best_model = comparison_df.iloc[0]
                st.success(f"""
                🏆 **Meilleur modèle: {best_model['Modèle']}**
                
                - Accuracy: {best_model['Accuracy']:.4f}
                - Précision: {best_model['Précision']:.4f}
                - Rappel: {best_model['Rappel']:.4f}
                - F1-Score: {best_model['F1-Score']:.4f}
                """)
                
                # Analyse comparative
                st.markdown("### 💡 Analyse comparative")
                st.info("""
                **Naive Bayes vs Decision Tree:**
                
                - **Naive Bayes**: Rapide, simple, assume l'indépendance des features
                  - Fonctionne bien avec peu de données
                  - Performant avec des features catégorielles
                  
                - **Decision Tree**: Plus flexible, capture les interactions non-linéaires
                  - Peut sur-apprendre (overfitting) si trop profond
                  - Importance des features visible
                  - Interprétable visuellement
                
                Le choix dépend du compromis entre simplicité et performance!
                """)

# ============================================================================
# HEART DISEASE - COMPARAISON GLOBALE
# ============================================================================

elif part == "❤️ HEART - 📊 Comparaison":
    st.header("❤️ Part II - Heart Disease: Comparaison Globale")
    
    if not heart_data_available:
        st.error("❌ Le fichier 'heart-disease-UCI.csv' n'a pas été trouvé!")
    elif len(st.session_state.heart_model_results) == 0:
        st.warning("⚠️ Aucun modèle entraîné! Entraînez des modèles dans les parties précédentes.")
    else:
        st.markdown("## 🏆 Tableau de bord complet - Heart Disease")
        
        # Récapitulatif des données
        st.markdown("### 📋 Récapitulatif du dataset")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total patients", len(heart_df_full))
        with col2:
            malades = heart_df_full['target'].sum()
            st.metric("Patients malades", malades)
        with col3:
            st.metric("Taux de maladie", f"{malades/len(heart_df_full)*100:.1f}%")
        with col4:
            st.metric("Features", len(heart_df_full.columns))
        
        # Comparaison des modèles
        st.markdown("### 🎯 Comparaison des performances")
        
        comparison_data = []
        for model_key, model_data in st.session_state.heart_model_results.items():
            results = model_data['results']
            comparison_data.append({
                'Modèle': model_data['name'],
                'Type': 'Naive Bayes' if 'NB' in model_key else 'Decision Tree',
                'Accuracy': results['accuracy'],
                'Précision': results['precision'],
                'Rappel': results['recall'],
                'F1-Score': results['f1_score']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        st.dataframe(comparison_df.style.highlight_max(
            axis=0, 
            subset=['Accuracy', 'Précision', 'Rappel', 'F1-Score'],
            color='lightgreen'
        ).format({
            'Accuracy': '{:.4f}',
            'Précision': '{:.4f}',
            'Rappel': '{:.4f}',
            'F1-Score': '{:.4f}'
        }), width=1000)
        
        # Graphique radar
        st.markdown("### 📊 Graphique Radar de comparaison")
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        metrics = ['Accuracy', 'Précision', 'Rappel', 'F1-Score']
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        for idx, row in comparison_df.iterrows():
            values = row[metrics].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=row['Modèle'])
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Comparaison des métriques par modèle', size=15, y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        st.pyplot(fig)
        
        # Meilleur modèle
        best = comparison_df.iloc[0]
        st.success(f"""
        🏆 **Champion: {best['Modèle']}**
        
        - Type: {best['Type']}
        - F1-Score: **{best['F1-Score']:.4f}**
        - Accuracy: {best['Accuracy']:.4f}
        - Balance Précision/Rappel: {best['Précision']:.4f} / {best['Rappel']:.4f}
        """)
        
        # Conclusions
        st.markdown("### 💡 Conclusions")
        st.info(f"""
        **Analyse du dataset Heart Disease UCI:**
        
        1. **Dataset équilibré**: Environ {heart_df_full['target'].mean()*100:.1f}% de malades
        2. **Features importantes**: Age, sexe, type de douleur thoracique, cholestérol
        3. **Facteurs de risque**: Les hommes et les patients plus âgés sont plus à risque
        
        **Performance des modèles:**
        
        - **Naive Bayes**: Rapide, bon pour features catégorielles, assume l'indépendance
        - **Decision Tree**: Flexible, capture interactions, risque de sur-apprentissage
        
        **Recommandation**: Le modèle {best['Modèle']} est le plus performant avec un F1-Score de {best['F1-Score']:.4f}.
        
        Pour la production, il faudrait:
        - Valider avec cross-validation
        - Tester d'autres algorithmes (Random Forest, SVM, etc.)
        - Optimiser les hyperparamètres
        - Analyser les erreurs de prédiction
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><b>TP 3 - Machine Learning I - Classification Supervisée</b></p>
    <p>Analyse complète du Dataset Titanic</p>
    <p><i>Toutes les parties du TP dans une interface unifiée</i></p>
</div>
""", unsafe_allow_html=True)
