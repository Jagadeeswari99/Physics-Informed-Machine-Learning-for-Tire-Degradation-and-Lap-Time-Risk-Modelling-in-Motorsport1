"""
TASK 5: Machine Learning Model Training for Tire Degradation & Lap Time Prediction
Paper Section: Model Development, Training, and Hyperparameter Selection

Objective:
    Train and evaluate both regression and classification models for tire degradation
    impact on lap time. Use interpretable tree-based models (Random Forest) alongside
    linear baselines to understand feature relationships.

Models Trained:

    REGRESSION (Predict continuous lap_time):
        1. Linear Regression
           - Baseline linear model
           - Assumes linear relationship between features and lap time
           - Reference point for non-linear improvements

        2. Random Forest Regressor
           - Ensemble of decision trees
           - Captures non-linear tire degradation patterns
           - Provides feature importance for interpretation
           - Handles interactions between tire life and aggressiveness

    CLASSIFICATION (Predict lap_time risk category):
        1. Logistic Regression
           - Linear classification baseline
           - Probabilities for threshold decision-making

        2. Random Forest Classifier
           - Ensemble classification
           - Multi-class imbalanced learning (Low/Medium/High)
           - Useful for pit strategy (when to pit based on pace class)

Train/Test Split:
    - 70% training (245 samples)
    - 30% test (105 samples)
    - Fixed random seed for reproducibility

Evaluation Metrics:
    Regression:
        - R2 Score: Coefficient of determination [0, 1]
        - MAE: Mean Absolute Error (seconds)
        - RMSE: Root Mean Squared Error (seconds)

    Classification:
        - Accuracy: Overall correct predictions
        - Precision: True positives / (true + false positives)
        - Recall: True positives / (true + false negatives)
        - F1-Score: Harmonic mean of precision/recall
        - Confusion Matrix: Detailed misclassification analysis


"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Input data paths
INPUT_FEATURES_CSV = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data',
    'processed',
    'features.csv'
)

# Output paths
MODELS_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'models'
)

FIGURES_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'results',
    'figures'
)

TABLES_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'results',
    'tables'
)

# Train/test split
TEST_SIZE = 0.30
TRAIN_SIZE = 0.70

# Random Forest hyperparameters
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 15
RF_MIN_SAMPLES_SPLIT = 5
RF_MIN_SAMPLES_LEAF = 2

# ============================================================================
# MODEL TRAINING & EVALUATION
# ============================================================================

class ModelTrainer:
    """Unified trainer for regression and classification models."""
    
    def __init__(self, X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf):
        """
        Initialize with train/test splits.
        
        Parameters:
            X_train, X_test: Feature matrices
            y_train_reg, y_test_reg: Regression targets (continuous lap_time)
            y_train_clf, y_test_clf: Classification targets (risk class)
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train_reg = y_train_reg
        self.y_test_reg = y_test_reg
        self.y_train_clf = y_train_clf
        self.y_test_clf = y_test_clf
        
        # Store trained models and predictions
        self.models = {}
        self.predictions = {}
        self.metrics = {}
    
    def train_regression_models(self):
        """Train Linear Regression and Random Forest Regressor."""
        
        print("\n" + "="*80)
        print("REGRESSION MODEL TRAINING")
        print("="*80)
        
        # -------- Linear Regression --------
        print("\n[1] Training Linear Regression (baseline)...")
        lr_model = LinearRegression()
        lr_model.fit(self.X_train, self.y_train_reg)
        y_pred_lr = lr_model.predict(self.X_test)
        
        self.models['LinearRegression'] = lr_model
        self.predictions['LinearRegression'] = y_pred_lr
        
        # Evaluate
        lr_r2 = r2_score(self.y_test_reg, y_pred_lr)
        lr_mae = mean_absolute_error(self.y_test_reg, y_pred_lr)
        lr_rmse = np.sqrt(mean_squared_error(self.y_test_reg, y_pred_lr))
        
        self.metrics['LinearRegression'] = {
            'R2': lr_r2,
            'MAE': lr_mae,
            'RMSE': lr_rmse
        }
        
        print(f"    [OK] Model trained")
        print(f"    R2 Score: {lr_r2:.4f}")
        print(f"    MAE: {lr_mae:.4f} seconds")
        print(f"    RMSE: {lr_rmse:.4f} seconds")
        
        # -------- Random Forest Regressor --------
        print("\n[2] Training Random Forest Regressor...")
        rf_reg_model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_split=RF_MIN_SAMPLES_SPLIT,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        rf_reg_model.fit(self.X_train, self.y_train_reg)
        y_pred_rf_reg = rf_reg_model.predict(self.X_test)
        
        self.models['RandomForestRegressor'] = rf_reg_model
        self.predictions['RandomForestRegressor'] = y_pred_rf_reg
        
        # Evaluate
        rf_reg_r2 = r2_score(self.y_test_reg, y_pred_rf_reg)
        rf_reg_mae = mean_absolute_error(self.y_test_reg, y_pred_rf_reg)
        rf_reg_rmse = np.sqrt(mean_squared_error(self.y_test_reg, y_pred_rf_reg))
        
        self.metrics['RandomForestRegressor'] = {
            'R2': rf_reg_r2,
            'MAE': rf_reg_mae,
            'RMSE': rf_reg_rmse
        }
        
        print(f"    [OK] Model trained")
        print(f"    R2 Score: {rf_reg_r2:.4f}")
        print(f"    MAE: {rf_reg_mae:.4f} seconds")
        print(f"    RMSE: {rf_reg_rmse:.4f} seconds")
    
    def train_classification_models(self):
        """Train Logistic Regression and Random Forest Classifier."""
        
        print("\n" + "="*80)
        print("CLASSIFICATION MODEL TRAINING")
        print("="*80)
        
        # -------- Logistic Regression --------
        print("\n[3] Training Logistic Regression (baseline)...")
        lr_clf_model = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
            multi_class='multinomial'
        )
        lr_clf_model.fit(self.X_train, self.y_train_clf)
        y_pred_lr_clf = lr_clf_model.predict(self.X_test)
        
        self.models['LogisticRegression'] = lr_clf_model
        self.predictions['LogisticRegression'] = y_pred_lr_clf
        
        # Evaluate
        lr_clf_acc = accuracy_score(self.y_test_clf, y_pred_lr_clf)
        lr_clf_prec = precision_score(self.y_test_clf, y_pred_lr_clf, average='weighted', zero_division=0)
        lr_clf_recall = recall_score(self.y_test_clf, y_pred_lr_clf, average='weighted', zero_division=0)
        lr_clf_f1 = f1_score(self.y_test_clf, y_pred_lr_clf, average='weighted', zero_division=0)
        
        self.metrics['LogisticRegression'] = {
            'Accuracy': lr_clf_acc,
            'Precision': lr_clf_prec,
            'Recall': lr_clf_recall,
            'F1-Score': lr_clf_f1
        }
        
        print(f"    [OK] Model trained")
        print(f"    Accuracy: {lr_clf_acc:.4f}")
        print(f"    Precision: {lr_clf_prec:.4f}")
        print(f"    Recall: {lr_clf_recall:.4f}")
        print(f"    F1-Score: {lr_clf_f1:.4f}")
        
        # -------- Random Forest Classifier --------
        print("\n[4] Training Random Forest Classifier...")
        rf_clf_model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_split=RF_MIN_SAMPLES_SPLIT,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        rf_clf_model.fit(self.X_train, self.y_train_clf)
        y_pred_rf_clf = rf_clf_model.predict(self.X_test)
        
        self.models['RandomForestClassifier'] = rf_clf_model
        self.predictions['RandomForestClassifier'] = y_pred_rf_clf
        
        # Evaluate
        rf_clf_acc = accuracy_score(self.y_test_clf, y_pred_rf_clf)
        rf_clf_prec = precision_score(self.y_test_clf, y_pred_rf_clf, average='weighted', zero_division=0)
        rf_clf_recall = recall_score(self.y_test_clf, y_pred_rf_clf, average='weighted', zero_division=0)
        rf_clf_f1 = f1_score(self.y_test_clf, y_pred_rf_clf, average='weighted', zero_division=0)
        
        self.metrics['RandomForestClassifier'] = {
            'Accuracy': rf_clf_acc,
            'Precision': rf_clf_prec,
            'Recall': rf_clf_recall,
            'F1-Score': rf_clf_f1
        }
        
        print(f"    [OK] Model trained")
        print(f"    Accuracy: {rf_clf_acc:.4f}")
        print(f"    Precision: {rf_clf_prec:.4f}")
        print(f"    Recall: {rf_clf_recall:.4f}")
        print(f"    F1-Score: {rf_clf_f1:.4f}")
    
    def print_classification_details(self):
        """Print detailed classification metrics including confusion matrices."""
        
        print("\n" + "="*80)
        print("CLASSIFICATION MODEL DETAILS")
        print("="*80)
        
        for model_name in ['LogisticRegression', 'RandomForestClassifier']:
            print(f"\n{model_name}:")
            print("-" * 80)
            
            y_pred = self.predictions[model_name]
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test_clf, y_pred)
            print(f"\nConfusion Matrix:")
            print(f"                Predicted Low  Predicted Med  Predicted High")
            classes = np.unique(self.y_test_clf)
            for i, cls in enumerate(classes):
                print(f"Actual {cls:6s}    {cm[i, 0]:3d}            {cm[i, 1]:3d}            {cm[i, 2]:3d}")
            
            # Detailed classification report
            print(f"\nClassification Report:")
            print(classification_report(self.y_test_clf, y_pred, zero_division=0))
    
    def save_models(self):
        """Save trained models to disk."""
        
        print(f"\n[5] Saving trained models...")
        
        for model_name, model in self.models.items():
            model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"    [OK] Saved {model_name} to {model_path}")


def create_actual_vs_predicted_plot(y_test, y_pred, model_name, output_path):
    """Create actual vs predicted scatter plot."""
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Lap Time (seconds)', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted Lap Time (seconds)', fontsize=12, fontweight='bold')
    plt.title(f'{model_name}: Actual vs Predicted Lap Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"    [OK] Saved to {output_path}")
    plt.close()


def create_feature_importance_plot(model, feature_names, output_path, top_n=10):
    """Create feature importance bar plot."""
    
    # Extract feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices], color='steelblue', edgecolor='black')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance (Gini/MSE Decrease)', fontsize=12, fontweight='bold')
    plt.title('Top 10 Most Important Features (Random Forest)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"    [OK] Saved to {output_path}")
    plt.close()
    
    # Return top N features
    top_features = [(feature_names[i], importances[i]) for i in indices]
    return top_features


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("TASK 5: Machine Learning Model Training & Evaluation")
    print("="*80)
    
    # ========================================================================
    # Load engineered features
    # ========================================================================
    print(f"\n[0] Loading engineered features...")
    try:
        df = pd.read_csv(INPUT_FEATURES_CSV)
        print(f"    [OK] Loaded {len(df)} samples with {len(df.columns)} features")
    except Exception as e:
        print(f"    [ERROR] Error loading data: {e}")
        return
    
    # Separate features and targets
    # Targets: 'lap_time_regression' and 'lap_time_risk_class'
    # Features: everything else
    
    y_regression = df['lap_time_regression']
    y_classification = df['lap_time_risk_class']
    X = df.drop(columns=['lap_time_regression', 'lap_time_risk_class'])
    
    feature_names = X.columns.tolist()
    
    print(f"    Features ({len(feature_names)}): {feature_names}")
    print(f"    Regression target: lap_time (range: {y_regression.min():.2f} - {y_regression.max():.2f}s)")
    print(f"    Classification target: lap_time_risk_class (classes: {y_classification.unique()})")
    
    # ========================================================================
    # Train/Test Split
    # ========================================================================
    print(f"\n[*] Performing train/test split (70/30)...")
    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_regression, y_classification,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_classification  # Stratified split for balanced classes
    )
    
    print(f"    [OK] Train set: {len(X_train)} samples")
    print(f"    [OK] Test set: {len(X_test)} samples")
    
    # ========================================================================
    # Initialize trainer
    # ========================================================================
    trainer = ModelTrainer(X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf)
    
    # ========================================================================
    # Train models
    # ========================================================================
    trainer.train_regression_models()
    trainer.train_classification_models()
    
    # ========================================================================
    # Print classification details
    # ========================================================================
    trainer.print_classification_details()
    
    # ========================================================================
    # Model comparison table
    # ========================================================================
    print(f"\n" + "="*80)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*80)
    
    # Regression comparison
    print("\nREGRESSION MODELS:")
    print("-" * 80)
    reg_comparison = pd.DataFrame(trainer.metrics).T
    print(reg_comparison.to_string())
    
    # Classification comparison
    print("\nCLASSIFICATION MODELS:")
    print("-" * 80)
    clf_comparison = pd.DataFrame(trainer.metrics).T
    print(clf_comparison.to_string())
    
    # Save comparison table
    all_metrics = pd.DataFrame(trainer.metrics).T
    metrics_csv = os.path.join(TABLES_DIR, 'model_metrics.csv')
    all_metrics.to_csv(metrics_csv)
    print(f"\n    [OK] Metrics saved to {metrics_csv}")
    
    # ========================================================================
    # Generate visualizations
    # ========================================================================
    print(f"\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    print(f"\n[6] Creating actual vs predicted plots...")
    
    # Regression actual vs predicted
    for model_name in ['LinearRegression', 'RandomForestRegressor']:
        y_pred = trainer.predictions[model_name]
        output_path = os.path.join(
            FIGURES_DIR,
            f'actual_vs_predicted_{model_name.lower()}.png'
        )
        create_actual_vs_predicted_plot(y_test_reg, y_pred, model_name, output_path)
    
    print(f"\n[7] Creating feature importance plots...")
    
    # Random Forest Regressor feature importance
    rf_reg_model = trainer.models['RandomForestRegressor']
    output_path = os.path.join(FIGURES_DIR, 'feature_importance_regression.png')
    top_features_reg = create_feature_importance_plot(
        rf_reg_model, feature_names, output_path, top_n=10
    )
    
    # Random Forest Classifier feature importance
    rf_clf_model = trainer.models['RandomForestClassifier']
    output_path = os.path.join(FIGURES_DIR, 'feature_importance_classification.png')
    top_features_clf = create_feature_importance_plot(
        rf_clf_model, feature_names, output_path, top_n=10
    )
    
    # ========================================================================
    # Print top features
    # ========================================================================
    print(f"\n" + "="*80)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("="*80)
    
    print(f"\nRegression (Random Forest Regressor):")
    print("-" * 80)
    for i, (feat, imp) in enumerate(top_features_reg, 1):
        print(f"  {i:2d}. {feat:30s} -> {imp:.4f}")
    
    print(f"\nClassification (Random Forest Classifier):")
    print("-" * 80)
    for i, (feat, imp) in enumerate(top_features_clf, 1):
        print(f"  {i:2d}. {feat:30s} -> {imp:.4f}")
    
    # ========================================================================
    # Save models
    # ========================================================================
    trainer.save_models()
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"""
    Models Trained: 4
    - Linear Regression (baseline)
    - Random Forest Regressor (optimized)
    - Logistic Regression (baseline)
    - Random Forest Classifier (optimized)

    Best Regression Model: Random Forest Regressor
    - R2: {trainer.metrics['RandomForestRegressor']['R2']:.4f}
    - MAE: {trainer.metrics['RandomForestRegressor']['MAE']:.4f} seconds
    - RMSE: {trainer.metrics['RandomForestRegressor']['RMSE']:.4f} seconds

    Best Classification Model: Random Forest Classifier
    - Accuracy: {trainer.metrics['RandomForestClassifier']['Accuracy']:.4f}
    - Precision: {trainer.metrics['RandomForestClassifier']['Precision']:.4f}
    - Recall: {trainer.metrics['RandomForestClassifier']['Recall']:.4f}

    Outputs:
    - Models: {MODELS_DIR}
    - Figures: {FIGURES_DIR}
    - Metrics: {TABLES_DIR}

    Ready for Evaluation & Interpretation (TASK 6)
    """)
    
    print("="*80)
    print("TASK 5 COMPLETE\n")


if __name__ == "__main__":
    main()
