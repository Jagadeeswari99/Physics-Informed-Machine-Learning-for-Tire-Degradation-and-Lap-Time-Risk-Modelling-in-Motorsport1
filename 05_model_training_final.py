"""
Final Model Training & Evaluation
Paper Section: Final Experiments and Results

Loads: data/features/X_final.csv, y_lap_time_final.csv, y_risk_final.csv
Trains: LinearRegression, RandomForestRegressor, LogisticRegression, RandomForestClassifier
Evaluates regression and classification metrics and saves plots, models, and metrics.

Constraints:
 - Fixed random seed
 - No hyperparameter tuning
 - No cross-validation
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Paths
FEATURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'features')
X_PATH = os.path.join(FEATURES_DIR, 'X_final.csv')
Y_REG_PATH = os.path.join(FEATURES_DIR, 'y_lap_time_final.csv')
Y_RISK_PATH = os.path.join(FEATURES_DIR, 'y_risk_final.csv')

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures', 'final')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models', 'final')
TABLES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'tables')

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

TEST_SIZE = 0.30

# Helper plots

def plot_actual_vs_pred(y_true, y_pred, title, outpath):
    plt.figure(figsize=(7,6))
    plt.scatter(y_true, y_pred, alpha=0.6, s=40, edgecolors='k', lw=0.4)
    mn = min(min(y_true), min(y_pred))
    mx = max(max(y_true), max(y_pred))
    plt.plot([mn,mx],[mn,mx],'r--', lw=1.5)
    plt.xlabel('Actual Lap Time (s)', fontsize=11, fontweight='bold')
    plt.ylabel('Predicted Lap Time (s)', fontsize=11, fontweight='bold')
    plt.title(title, fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(names, importances, outpath, top_n=10):
    idx = np.argsort(importances)[::-1][:top_n]
    top_names = [names[i] for i in idx]
    top_imps = importances[idx]
    plt.figure(figsize=(8,6))
    y_pos = np.arange(len(top_names))
    plt.barh(y_pos, top_imps[::-1], color='steelblue', edgecolor='k')
    plt.yticks(y_pos, top_names[::-1])
    plt.xlabel('Feature importance', fontsize=11, fontweight='bold')
    plt.title('Top feature importances', fontsize=13, fontweight='bold')
    plt.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print('\nLoading final feature matrices...')
    X = pd.read_csv(X_PATH)
    y_reg = pd.read_csv(Y_REG_PATH).squeeze()
    y_risk = pd.read_csv(Y_RISK_PATH).squeeze()
    print(f'Loaded X shape: {X.shape}, targets: {len(y_reg)}, {len(y_risk)}')

    # Basic imputation for missing values introduced by merging real laps
    # Numeric columns: fill with median. Categorical: fill with mode or 'Unknown'.
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    if len(num_cols) > 0:
        medians = X[num_cols].median()
        X[num_cols] = X[num_cols].fillna(medians)

    for c in cat_cols:
        if X[c].isnull().any():
            try:
                mode = X[c].mode().iloc[0]
            except Exception:
                mode = 'Unknown'
            X[c] = X[c].fillna(mode)

    # Re-check for any remaining NaNs and drop rows if necessary (last resort)
    if X.isnull().any().any():
        n_before = len(X)
        X = X.dropna()
        y_reg = y_reg.loc[X.index]
        y_risk = y_risk.loc[X.index]
        print(f'Dropped {n_before - len(X)} rows due to persistent NaNs')

    # Drop rows where targets are missing
    mask_targets = y_reg.notna() & y_risk.notna()
    if not mask_targets.all():
        n_before = len(X)
        X = X.loc[mask_targets].reset_index(drop=True)
        y_reg = y_reg.loc[mask_targets].reset_index(drop=True)
        y_risk = y_risk.loc[mask_targets].reset_index(drop=True)
        print(f'Dropped {n_before - len(X)} rows due to missing targets')

    # Train/test split
    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_risk, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_risk
    )

    # Check classification target classes
    unique_classes = pd.Series(y_train_clf).unique()
    train_classification = True
    if len(unique_classes) < 2:
        train_classification = False
        print(f"Warning: classification target has only one class ({unique_classes}). Skipping classification training.")

    # Models
    lr = LinearRegression()
    rf_reg = RandomForestRegressor(random_state=RANDOM_SEED)

    logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    rf_clf = RandomForestClassifier(random_state=RANDOM_SEED)

    # Train regression
    print('\nTraining Linear Regression...')
    lr.fit(X_train, y_train_reg)
    y_pred_lr = lr.predict(X_test)

    print('Training Random Forest Regressor...')
    rf_reg.fit(X_train, y_train_reg)
    y_pred_rf = rf_reg.predict(X_test)

    # Evaluate regression
    def reg_metrics(y_true, y_pred):
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return r2, mae, rmse

    lr_metrics = reg_metrics(y_test_reg, y_pred_lr)
    rf_metrics = reg_metrics(y_test_reg, y_pred_rf)

    # Save actual vs predicted plots
    plot_actual_vs_pred(y_test_reg.values, y_pred_lr, 'Linear Regression: Actual vs Predicted', os.path.join(FIGURES_DIR, 'actual_vs_predicted_linearregression.png'))
    plot_actual_vs_pred(y_test_reg.values, y_pred_rf, 'Random Forest Regressor: Actual vs Predicted', os.path.join(FIGURES_DIR, 'actual_vs_predicted_randomforest_regressor.png'))

    # Train classification
    if train_classification:
        print('\nTraining Logistic Regression (classification)...')
        logreg.fit(X_train, y_train_clf)
        y_pred_log = logreg.predict(X_test)

        print('Training Random Forest Classifier...')
        rf_clf.fit(X_train, y_train_clf)
        y_pred_rf_clf = rf_clf.predict(X_test)
    else:
        y_pred_log = None
        y_pred_rf_clf = None

    # Evaluate classification
    def clf_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        return acc, macro_f1

    if train_classification:
        logreg_metrics = clf_metrics(y_test_clf, y_pred_log)
        rf_clf_metrics = clf_metrics(y_test_clf, y_pred_rf_clf)
    else:
        logreg_metrics = (None, None)
        rf_clf_metrics = (None, None)

    # Feature importance plots
    feat_names = X.columns.tolist()
    plot_feature_importance(feat_names, rf_reg.feature_importances_, os.path.join(FIGURES_DIR, 'feature_importance_regression_final.png'))
    if train_classification:
        plot_feature_importance(feat_names, rf_clf.feature_importances_, os.path.join(FIGURES_DIR, 'feature_importance_classification_final.png'))

    # Save models
    with open(os.path.join(MODELS_DIR, 'LinearRegression.pkl'), 'wb') as f:
        pickle.dump(lr, f)
    with open(os.path.join(MODELS_DIR, 'RandomForestRegressor.pkl'), 'wb') as f:
        pickle.dump(rf_reg, f)
    if train_classification:
        with open(os.path.join(MODELS_DIR, 'LogisticRegression.pkl'), 'wb') as f:
            pickle.dump(logreg, f)
        with open(os.path.join(MODELS_DIR, 'RandomForestClassifier.pkl'), 'wb') as f:
            pickle.dump(rf_clf, f)

    # Save metrics table
    metrics = {
        'LinearRegression': {'R2': lr_metrics[0], 'MAE': lr_metrics[1], 'RMSE': lr_metrics[2]},
        'RandomForestRegressor': {'R2': rf_metrics[0], 'MAE': rf_metrics[1], 'RMSE': rf_metrics[2]}
    }
    if train_classification:
        metrics['LogisticRegression'] = {'Accuracy': logreg_metrics[0], 'MacroF1': logreg_metrics[1]}
        metrics['RandomForestClassifier'] = {'Accuracy': rf_clf_metrics[0], 'MacroF1': rf_clf_metrics[1]}
    metrics_df = pd.DataFrame(metrics).T
    metrics_csv = os.path.join(TABLES_DIR, 'final_model_metrics.csv')
    metrics_df.to_csv(metrics_csv)

    print('\nFinal training complete. Metrics:')
    print(metrics_df)
    print(f'Artifacts saved: models -> {MODELS_DIR}, figures -> {FIGURES_DIR}, metrics -> {metrics_csv}')


if __name__ == '__main__':
    main()
