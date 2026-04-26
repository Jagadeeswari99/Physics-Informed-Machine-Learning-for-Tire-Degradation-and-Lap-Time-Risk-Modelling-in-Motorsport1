"""
TASK 6: Evaluation & Interpretation
Paper Section: Model Evaluation and Interpretability

This script loads the processed features and pretrained models, evaluates their
performance on a held-out test split (same split strategy used during training),
computes regression and classification metrics, and produces publication-quality
figures: Actual vs Predicted (regression) and Feature Importance (Random Forest).

Outputs:
 - results/figures/actual_vs_predicted_*.png
 - results/figures/feature_importance_*.png
 - results/tables/model_metrics.csv

Notes:
 - Uses the same random seed and stratified split as training for comparability.
 - Does not retrain models; only loads saved models from `models/`.


"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Configuration
RANDOM_SEED = 42
TEST_SIZE = 0.30

# Paths
FEATURES_CSV = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'features.csv')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
TABLES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'tables')

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

# Helper plotting utilities

def plot_actual_vs_pred(y_true, y_pred, model_name, outpath):
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.6, s=40, edgecolors='k', lw=0.4)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], 'r--', lw=1.5)
    plt.xlabel('Actual Lap Time (s)', fontsize=11, fontweight='bold')
    plt.ylabel('Predicted Lap Time (s)', fontsize=11, fontweight='bold')
    plt.title(f'{model_name}: Actual vs Predicted', fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(feature_names, importances, outpath, top_n=10):
    indices = np.argsort(importances)[::-1][:top_n]
    top_feats = [feature_names[i] for i in indices]
    top_imps = importances[indices]

    plt.figure(figsize=(8, 6))
    y_pos = np.arange(len(top_feats))
    plt.barh(y_pos, top_imps[::-1], align='center', color='steelblue', edgecolor='k')
    plt.yticks(y_pos, top_feats[::-1], fontsize=10)
    plt.xlabel('Feature importance', fontsize=11, fontweight='bold')
    plt.title('Top feature importances', fontsize=13, fontweight='bold')
    plt.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print('\n' + '='*80)
    print('TASK 6: Evaluation & Interpretation')
    print('='*80)

    # Load features
    try:
        df = pd.read_csv(FEATURES_CSV)
    except Exception as e:
        print(f'Error loading features CSV: {e}')
        return

    # Prepare X and y
    y_reg = df['lap_time_regression']
    y_clf = df['lap_time_risk_class']
    X = df.drop(columns=['lap_time_regression', 'lap_time_risk_class'])
    feature_names = X.columns.tolist()

    # Train/test split (same procedure as training script)
    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_clf
    )

    print(f'Loaded {len(df)} samples; Test set has {len(X_test)} samples')

    # Load models
    models_to_load = {
        'LinearRegression': os.path.join(MODELS_DIR, 'LinearRegression.pkl'),
        'RandomForestRegressor': os.path.join(MODELS_DIR, 'RandomForestRegressor.pkl'),
        'LogisticRegression': os.path.join(MODELS_DIR, 'LogisticRegression.pkl'),
        'RandomForestClassifier': os.path.join(MODELS_DIR, 'RandomForestClassifier.pkl')
    }

    models = {}
    for name, path in models_to_load.items():
        try:
            with open(path, 'rb') as f:
                models[name] = pickle.load(f)
            print(f'Loaded model: {name}')
        except Exception as e:
            print(f'Warning: could not load {name} from {path}: {e}')

    # Evaluate regressors
    reg_results = {}
    for name in ['LinearRegression', 'RandomForestRegressor']:
        if name not in models:
            continue
        model = models[name]
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test_reg, y_pred)
        mae = mean_absolute_error(y_test_reg, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred))
        reg_results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}

        # Plot actual vs predicted
        outpath = os.path.join(FIGURES_DIR, f'actual_vs_predicted_{name.lower()}.png')
        plot_actual_vs_pred(y_test_reg.values, y_pred, name, outpath)

    # Evaluate classifiers
    clf_results = {}
    for name in ['LogisticRegression', 'RandomForestClassifier']:
        if name not in models:
            continue
        model = models[name]
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test_clf, y_pred)
        f1 = f1_score(y_test_clf, y_pred, average='macro', zero_division=0)
        clf_results[name] = {'Accuracy': acc, 'MacroF1': f1}

        # Confusion matrix and classification report
        cm = confusion_matrix(y_test_clf, y_pred, labels=model.classes_)
        print('\n' + '-'*60)
        print(f'Confusion matrix for {name}:')
        print('Labels:', list(model.classes_))
        print(cm)
        print('\nClassification report:')
        print(classification_report(y_test_clf, y_pred, zero_division=0))

    # Feature importance (Random Forests)
    top_features = {}
    if 'RandomForestRegressor' in models:
        rf_reg = models['RandomForestRegressor']
        importances = rf_reg.feature_importances_
        outpath = os.path.join(FIGURES_DIR, 'feature_importance_regression.png')
        plot_feature_importance(feature_names, importances, outpath, top_n=10)
        top_features['regression'] = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]

    if 'RandomForestClassifier' in models:
        rf_clf = models['RandomForestClassifier']
        importances = rf_clf.feature_importances_
        outpath = os.path.join(FIGURES_DIR, 'feature_importance_classification.png')
        plot_feature_importance(feature_names, importances, outpath, top_n=10)
        top_features['classification'] = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]

    # Save combined metrics table
    metrics = {}
    metrics.update({f'Regression::{k}': v for k, v in reg_results.items()})
    metrics.update({f'Classification::{k}': v for k, v in clf_results.items()})

    metrics_df = pd.DataFrame(metrics).T
    metrics_csv = os.path.join(TABLES_DIR, 'model_metrics.csv')
    metrics_df.to_csv(metrics_csv)
    print(f'\nSaved metrics to {metrics_csv}')

    # Print summary
    print('\n' + '='*60)
    print('Regression Results:')
    print(pd.DataFrame(reg_results).T)
    print('\nClassification Results:')
    print(pd.DataFrame(clf_results).T)

    print('\nTop features (Regression):')
    for feat, imp in top_features.get('regression', [])[:5]:
        print(f' - {feat}: {imp:.4f}')

    print('\nTop features (Classification):')
    for feat, imp in top_features.get('classification', [])[:5]:
        print(f' - {feat}: {imp:.4f}')

    print('\nTask 6 complete - figures and metrics saved.')


if __name__ == '__main__':
    main()
