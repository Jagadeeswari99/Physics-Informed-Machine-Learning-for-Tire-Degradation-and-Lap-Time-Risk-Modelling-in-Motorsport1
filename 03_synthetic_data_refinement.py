"""
TASK: Synthetic Data Refinement (Final Version)
Paper Section: Data Curation and Label Design

This script performs two minimal, well-documented refinements to the synthetic
lap-level dataset prior to model-ready feature engineering:

1) Soft correction of lap time saturation: applies heteroscedastic noise to laps
   where lap_time >= 108 s to remove hard saturation artifacts while preserving
   realistic variability. Values are clipped to [90, 112] seconds.

   Rationale: Soft saturation (adding small noise) is more realistic than hard
   caps because real-world timing has measurement noise and drivers/teams avoid
   strict plateaus - hard caps create artificial discontinuities learned by
   models.

2) Percentile-based risk label creation using a degradation index:
   degradation_index = 0.5*norm(tyre_life) + 0.3*norm(brake_events) + 0.2*norm(lap_time)

   Risk bins (percentiles):
     - Low:    bottom 25%
     - Medium: 25%-60%
     - High:   top 40%

Output saved to: data/processed/synthetic_lap_data_refined.csv


"""

import os
import numpy as np
import pandas as pd

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Paths (no hardcoded absolute paths)
INPUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic', 'synthetic_lap_data.csv')
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'synthetic_lap_data_refined.csv')

# Parameters
LAP_TIME_SATURATION_THRESHOLD = 108.0  # seconds
HETEROSCEDASTIC_STD = 0.4              # stddev applied to saturated laps
LAP_TIME_MIN = 90.0
LAP_TIME_MAX = 112.0

# ============================================================================
# Helpers
# ============================================================================

def normalize_series(s: pd.Series) -> pd.Series:
    """Min-max normalize a pandas Series to [0, 1].

    If the series is constant, return zeros to avoid division by zero.
    """
    if s.max() == s.min():
        return pd.Series(0.0, index=s.index)
    return (s - s.min()) / (s.max() - s.min())


# ============================================================================
# Main
# ============================================================================

def main():
    print('\n' + '='*72)
    print('Synthetic Data Refinement - soft saturation & percentile risk labels')
    print('='*72)

    # Load
    try:
        df = pd.read_csv(INPUT_CSV)
    except Exception as e:
        print(f'Error loading input CSV: {e}')
        return

    print(f'Loaded {len(df)} laps from {INPUT_CSV}')

    # Keep a copy of original lap_time for diagnostics
    df['lap_time_original'] = df['lap_time'].copy()

    # ------------------------------------------------------------------
    # Fix 1: Lap time saturation (soft constraint)
    # ------------------------------------------------------------------
    # Identify saturated laps
    mask_saturated = df['lap_time'] >= LAP_TIME_SATURATION_THRESHOLD
    n_saturated = mask_saturated.sum()
    print(f"\nFound {n_saturated} laps with lap_time >= {LAP_TIME_SATURATION_THRESHOLD}s")

    if n_saturated > 0:
        # Apply heteroscedastic noise: add N(0, HETEROSCEDASTIC_STD) to saturated laps
        # This softens plateaus while preserving central tendency
        noise = np.random.normal(loc=0.0, scale=HETEROSCEDASTIC_STD, size=n_saturated)
        df.loc[mask_saturated, 'lap_time'] = df.loc[mask_saturated, 'lap_time'] + noise

        # Clip to physically plausible bounds
        df['lap_time'] = df['lap_time'].clip(lower=LAP_TIME_MIN, upper=LAP_TIME_MAX)

        print(f'Applied heteroscedastic noise (std={HETEROSCEDASTIC_STD}) to saturated laps and clipped to [{LAP_TIME_MIN}, {LAP_TIME_MAX}]')
    else:
        print('No saturated laps found - no lap_time modification applied')

    # ------------------------------------------------------------------
    # Fix 2: Risk Label Creation (Percentile-Based)
    # ------------------------------------------------------------------
    # Build degradation index using normalized components
    # degradation_index = 0.5*norm(tyre_life) + 0.3*norm(brake_events) + 0.2*norm(lap_time)
    print('\nComputing degradation index (percentile-based risk labels)')

    # Ensure required columns exist
    required_cols = ['tyre_life', 'brake_events', 'lap_time']
    for c in required_cols:
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' missing from input data")

    norm_tyre = normalize_series(df['tyre_life'])
    norm_brake = normalize_series(df['brake_events'])
    norm_lap_time = normalize_series(df['lap_time'])

    df['degradation_index'] = (
        0.5 * norm_tyre + 0.3 * norm_brake + 0.2 * norm_lap_time
    )

    # Percentile-based thresholds
    p25 = np.percentile(df['degradation_index'], 25)
    p60 = np.percentile(df['degradation_index'], 60)

    def assign_risk(val):
        if val <= p25:
            return 'Low'
        if val <= p60:
            return 'Medium'
        return 'High'

    df['risk_level'] = df['degradation_index'].apply(assign_risk)

    # ------------------------------------------------------------------
    # Validation prints
    # ------------------------------------------------------------------
    print('\nClass distribution (risk_level):')
    print(df['risk_level'].value_counts(dropna=False).to_string())

    print('\nUpdated lap_time statistics:')
    print(df['lap_time'].describe().to_string())

    print('\nDegradation index percentiles:')
    print(f'  25th percentile: {p25:.4f}')
    print(f'  60th percentile: {p60:.4f}')

    # ------------------------------------------------------------------
    # Save refined dataset
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved refined dataset to: {OUTPUT_CSV}")

    print('\nRefinement complete')


if __name__ == '__main__':
    main()
