"""
Final Feature Engineering
Paper Section: Final Feature Preparation for Experiments

Loads: data/processed/synthetic_lap_data_refined.csv
Creates final feature matrix and targets for regression and classification.

Rules:
 - No new features beyond the requested list
 - No class balancing or sampling
 - Fixed random seed
 - Clear comments explain physical meaning
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

INPUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'synthetic_lap_data_refined.csv')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'features')
X_OUT = os.path.join(OUT_DIR, 'X_final.csv')
Y_REG_OUT = os.path.join(OUT_DIR, 'y_lap_time_final.csv')
Y_RISK_OUT = os.path.join(OUT_DIR, 'y_risk_final.csv')

COMPOUND_WEIGHTS = {'Soft': 1.2, 'Medium': 1.0, 'Hard': 0.8}
AGG_WEIGHTS = {'brake_events': 0.4, 'throttle_variance': 0.3, 'lateral_load_proxy': 0.3}

os.makedirs(OUT_DIR, exist_ok=True)


def normalize_series_minmax(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0,1]. If constant, return zeros."""
    if s.max() == s.min():
        return pd.Series(0.0, index=s.index)
    return (s - s.min()) / (s.max() - s.min())


def main():
    print('\nLoading refined synthetic dataset...')
    df = pd.read_csv(INPUT_CSV)
    print(f'Loaded {len(df)} rows')

    # No new features beyond the requested set
    # Compute tire_degradation_index: normalized tyre_life x compound weight
    norm_tyre = normalize_series_minmax(df['tyre_life'])
    compound_w = df['compound'].map(COMPOUND_WEIGHTS)
    df['tire_degradation_index'] = norm_tyre * compound_w
    # Physical meaning: captures relative tire age scaled by compound degradation rate

    # Aggressiveness score: weighted normalized brake, throttle variance, lateral load
    br_norm = normalize_series_minmax(df['brake_events'])
    th_norm = normalize_series_minmax(df['throttle_variance'])
    lat_norm = normalize_series_minmax(df['lateral_load_proxy'])
    df['aggressiveness_score'] = (
        AGG_WEIGHTS['brake_events'] * br_norm
        + AGG_WEIGHTS['throttle_variance'] * th_norm
        + AGG_WEIGHTS['lateral_load_proxy'] * lat_norm
    )
    # Physical meaning: higher values mean more aggressive driving (hard braking, erratic throttle, high lateral load)

    # Speed loss rate: rolling window=3 (current - value 2 laps before). NaNs for first 2 laps.
    df['speed_loss_rate'] = df['mean_speed'].diff(periods=2)
    # Physical meaning: short-term speed change as proxy for sudden grip loss

    # Fatigue proxy: brake_events x tyre_life scaled
    df['fatigue_proxy'] = (df['brake_events'] * df['tyre_life']) / 100.0
    # Physical meaning: cumulative mechanical/thermal load on tires from braking over life

    # One-hot encode compound (keep explicit three columns)
    compound_dummies = pd.get_dummies(df['compound'], prefix='compound')
    # Ensure order Soft, Medium, Hard exist
    for c in ['compound_Soft', 'compound_Medium', 'compound_Hard']:
        if c not in compound_dummies.columns:
            compound_dummies[c] = 0

    # Assemble feature dataframe
    feature_cols = [
        'tyre_life', 'mean_speed', 'brake_events', 'throttle_variance', 'lateral_load_proxy',
        'tire_degradation_index', 'aggressiveness_score', 'speed_loss_rate', 'fatigue_proxy'
    ]

    X = df[feature_cols].copy()

    # Standardize continuous inputs (zero mean, unit variance) - common preprocessing for many models
    scaler = StandardScaler()
    # Handle NaN in speed_loss_rate by filling with mean
    X['speed_loss_rate'] = X['speed_loss_rate'].fillna(X['speed_loss_rate'].mean())
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=feature_cols)

    # Append one-hot encoded compound
    X = pd.concat([X.reset_index(drop=True), compound_dummies[['compound_Soft', 'compound_Medium', 'compound_Hard']].reset_index(drop=True)], axis=1)

    # Targets
    y_reg = df['lap_time'].copy()         # regression target (seconds)
    y_risk = df['risk_level'].copy()     # classification target (Low/Medium/High)

    # Save outputs
    X.to_csv(X_OUT, index=False)
    y_reg.to_csv(Y_REG_OUT, index=False, header=['lap_time'])
    y_risk.to_csv(Y_RISK_OUT, index=False, header=['risk_level'])

    print(f'Wrote X_final to {X_OUT}')
    print(f'Wrote y_lap_time_final to {Y_REG_OUT}')
    print(f'Wrote y_risk_final to {Y_RISK_OUT}')
    print('\nFinal feature engineering complete')


if __name__ == '__main__':
    main()
