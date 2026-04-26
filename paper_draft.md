# Paper Draft — Machine Learning-Based Tire Degradation and Lap Time Performance Analysis

## Abstract

(Placeholder) We present an interpretable machine learning framework to model tire
degradation and its impact on lap time performance in motorsport. Using a
synthetic dataset calibrated with real telemetry, our tree-based models predict
lap times and categorize degradation risk with high fidelity.

## 1. Introduction & Motivation

- Motorsport teams require rapid, interpretable signals on tire condition to
  inform pit strategy.
- We develop a reproducible pipeline producing physics-informed features and
  interpretable models for lap time prediction.

## 2. Related Work

(Placeholder) Briefly cite tyre degradation modeling, vehicle dynamics, and
interpretable ML in motorsport contexts.

## 3. Methodology

### 3.1 Dataset
- Synthetic lap-level dataset (N=350) generated to model tyre life progression,
  mean speed, braking events, throttle variance, lateral load proxy, and lap
  time. Real FastF1 telemetry was used to calibrate ranges and validate patterns.

### 3.2 Feature Engineering
- Derived features:
  - `tire_degradation_index`: compound-weighted, normalized tire age
  - `aggressiveness_score`: weighted combination of brake events, throttle
    variance, lateral load
  - `speed_loss_rate`: short-term rolling speed change
  - `fatigue_proxy`: brake_events × tyre_life / 100
- One-hot encoded tire compound.

### 3.3 Modeling Pipeline
- Regression targets: lap time (s)
- Classification targets: risk level (Low/Medium/High)
- Models: Linear Regression, Random Forest Regressor, Logistic Regression,
  Random Forest Classifier

## 4. Experiments & Results

### 4.1 Metrics (Final)
- Regression (Random Forest Regressor): R² ≈ 0.946, RMSE ≈ 1.02 s, MAE ≈ 0.61 s
- Regression (Linear Regression): R² ≈ 0.935, RMSE ≈ 1.12 s, MAE ≈ 0.65 s
- Classification (Random Forest): Accuracy ≈ 0.990, Macro-F1 ≈ 0.992
- Classification (Logistic Regression): Accuracy ≈ 0.990, Macro-F1 ≈ 0.992

### 4.2 Figures
- Figures saved in `results/figures/final/`:
  - Actual vs Predicted (Linear Regression / RF Regressor)
  - Residual plots
  - Feature importances (RF)
  - Confusion matrices and risk distribution

### 4.3 Observations
- `tire_degradation_index`, `tyre_life`, and `fatigue_proxy` are the top
  predictors of lap time and risk level.
- Non-linear models (RF) capture degradation effects better than linear baselines.

## 5. Conclusion & Future Work

- The framework provides an interpretable and reproducible approach to model
  tire degradation effects on lap time and risk classification.
- Future work: validate on real race stints across circuits, include pit-stop
  modeling, and integrate time-series models for telemetry-level predictions.

## Figures & Tables (placeholders)
- Insert high-resolution PNGs and CSV tables from `results/`.


