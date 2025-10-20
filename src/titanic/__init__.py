"""
Module Titanic - Analyse et Classification
"""

from .utils import (
    load_titanic_data,
    add_child_column,
    convert_to_category,
    plot_survival_comparison,
    calculate_survival_stats
)

from .analysis import (
    analyze_survival_by_sex,
    analyze_survival_by_age_child,
    analyze_bias_in_child_definition,
    analyze_survival_by_child_and_sex
)

from .analysis_part_c import (
    analyze_survival_by_class,
    create_fare_categories,
    test_independence_pclass_fare2,
    analyze_survival_by_fare2
)

from .naive_bayes import (
    TitanicNaiveBayesClassifier,
    evaluate_classifier,
    compare_predictions_with_truth
)

from .decision_tree_models import (
    TitanicDecisionTreeClassifier,
    compare_models_performance,
    plot_models_comparison,
    prepare_data_with_all_features
)

__all__ = [
    'load_titanic_data',
    'add_child_column',
    'convert_to_category',
    'plot_survival_comparison',
    'calculate_survival_stats',
    'analyze_survival_by_sex',
    'analyze_survival_by_age_child',
    'analyze_bias_in_child_definition',
    'analyze_survival_by_child_and_sex',
    'analyze_survival_by_class',
    'create_fare_categories',
    'test_independence_pclass_fare2',
    'analyze_survival_by_fare2',
    'TitanicNaiveBayesClassifier',
    'evaluate_classifier',
    'compare_predictions_with_truth',
    'TitanicDecisionTreeClassifier',
    'compare_models_performance',
    'plot_models_comparison',
    'prepare_data_with_all_features'
]
