"""
Module Heart Disease - Analyse et Classification
"""

from .analysis import (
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

from .models import (
    split_heart_disease_data,
    HeartDiseaseNaiveBayesClassifier,
    HeartDiseaseDecisionTreeClassifier,
    visualize_evaluation_results
)

__all__ = [
    'load_heart_disease_data',
    'analyze_missing_data',
    'analyze_target_distribution',
    'analyze_disease_by_sex',
    'create_age_groups',
    'analyze_disease_by_age_group',
    'analyze_disease_by_sex_and_age',
    'analyze_disease_by_cp',
    'create_cholesterol_ranges',
    'split_heart_disease_data',
    'HeartDiseaseNaiveBayesClassifier',
    'HeartDiseaseDecisionTreeClassifier',
    'visualize_evaluation_results'
]
