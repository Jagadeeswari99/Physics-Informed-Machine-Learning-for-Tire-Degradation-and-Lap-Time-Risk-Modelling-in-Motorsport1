"""
Recompute risk labels using quantile-based bins (equal-frequency) to ensure
multiple classes are present, regenerate features, and retrain final models.

This script:
 - Loads `data/processed/merged_lap_data.csv`
 - Recomputes `degradation_index` (if missing) and assigns `risk_level`
   using `pd.qcut` into 3 equal bins: Low, Medium, High
 - Writes updated processed file to `data/processed/synthetic_lap_data_refined.csv`
 - Runs `src/04_feature_engineering_final.py` and `src/05_model_training_final.py`

Use when classification metrics are desired and current labeling produced
single-class outcomes.
"""

import os
import numpy as np
import pandas as pd
import subprocess

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

MERGED_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'merged_lap_data.csv')
OUTPUT_REFINED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'synthetic_lap_data_refined.csv')


def normalize_series(s: pd.Series) -> pd.Series:
    if s.max() == s.min():
        return pd.Series(0.0, index=s.index)
    return (s - s.min()) / (s.max() - s.min())


def main():
    print('Loading merged dataset...')
    df = pd.read_csv(MERGED_PATH)

    # Ensure degradation_index exists
    if 'degradation_index' not in df.columns:
        for c in ['tyre_life', 'brake_events', 'lap_time']:
            if c not in df.columns:
                raise KeyError(f"Required column {c} missing in merged data")
        df['degradation_index'] = 0.5*normalize_series(df['tyre_life']) + 0.3*normalize_series(df['brake_events']) + 0.2*normalize_series(df['lap_time'])

    # Create quantile-based risk labels (3 equal-sized bins)
    try:
        df['risk_level'] = pd.qcut(df['degradation_index'], q=3, labels=['Low', 'Medium', 'High'])
    except Exception as e:
        # Fallback to percentile-based if qcut fails
        p33 = np.percentile(df['degradation_index'], 33)
        p66 = np.percentile(df['degradation_index'], 66)
        def assign(v):
            if v <= p33:
                return 'Low'
            if v <= p66:
                return 'Medium'
            return 'High'
        df['risk_level'] = df['degradation_index'].apply(assign)

    # Save refined processed file (overwrite existing refined file)
    os.makedirs(os.path.dirname(OUTPUT_REFINED), exist_ok=True)
    df.to_csv(OUTPUT_REFINED, index=False)
    print(f'Wrote relabeled refined dataset to: {OUTPUT_REFINED} ({len(df)} rows)')

    # Run feature engineering and final training
    cwd = os.getcwd()
    print('Running feature engineering...')
    subprocess.run(["python", os.path.join('src', '04_feature_engineering_final.py')], check=True)
    print('Running final model training...')
    subprocess.run(["python", os.path.join('src', '05_model_training_final.py')], check=True)


if __name__ == '__main__':
    main()
