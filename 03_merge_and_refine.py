"""
Merge collected FastF1 laps with synthetic raw dataset and run refinement.

This will:
 - Load `data/synthetic/synthetic_lap_data.csv`
 - Load `data/raw/fastf1_real_laps.csv`
 - Append real laps (sampled) to synthetic data
 - Recompute soft saturation and percentile risk labels
 - Overwrite `data/processed/synthetic_lap_data_refined.csv` with merged result

Use with care: this replaces the refined synthetic file so downstream feature
engineering uses the merged dataset.
"""

import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SYNTH_RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic', 'synthetic_lap_data.csv')
REAL_RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'fastf1_real_laps.csv')
OUTPUT_REFINED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'synthetic_lap_data_refined.csv')
OUTPUT_MERGED_COPY = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'merged_lap_data.csv')

# Refinement parameters (match existing script)
LAP_TIME_SATURATION_THRESHOLD = 108.0
HETEROSCEDASTIC_STD = 0.4
LAP_TIME_MIN = 90.0
LAP_TIME_MAX = 112.0


def normalize_series(s: pd.Series) -> pd.Series:
    if s.max() == s.min():
        return pd.Series(0.0, index=s.index)
    return (s - s.min()) / (s.max() - s.min())


def main():
    print('Merging synthetic and FastF1 real laps')
    synth = pd.read_csv(SYNTH_RAW)
    real = pd.read_csv(REAL_RAW)

    # Ensure columns align: pick subset/rename from real
    expected_cols = ['lap_number','tyre_life','compound','mean_speed','brake_events','throttle_variance','lateral_load_proxy','lap_time']
    real = real.reindex(columns=expected_cols)

    merged = pd.concat([synth, real], ignore_index=True)

    # Re-index lap_number sequentially
    merged['lap_number'] = np.arange(1, len(merged) + 1)

    # Keep original lap_time copy
    merged['lap_time_original'] = merged['lap_time'].copy()

    # Soft saturation
    mask = merged['lap_time'] >= LAP_TIME_SATURATION_THRESHOLD
    n_sat = mask.sum()
    if n_sat > 0:
        noise = np.random.normal(loc=0.0, scale=HETEROSCEDASTIC_STD, size=n_sat)
        merged.loc[mask, 'lap_time'] = merged.loc[mask, 'lap_time'] + noise
        merged['lap_time'] = merged['lap_time'].clip(lower=LAP_TIME_MIN, upper=LAP_TIME_MAX)

    # Compute degradation index
    for c in ['tyre_life','brake_events','lap_time']:
        if c not in merged.columns:
            raise KeyError(f"Required column '{c}' missing after merge")

    norm_tyre = normalize_series(merged['tyre_life'])
    norm_brake = normalize_series(merged['brake_events'])
    norm_lap_time = normalize_series(merged['lap_time'])

    merged['degradation_index'] = 0.5*norm_tyre + 0.3*norm_brake + 0.2*norm_lap_time

    p25 = np.percentile(merged['degradation_index'], 25)
    p60 = np.percentile(merged['degradation_index'], 60)

    def assign_risk(v):
        if v <= p25:
            return 'Low'
        if v <= p60:
            return 'Medium'
        return 'High'

    merged['risk_level'] = merged['degradation_index'].apply(assign_risk)

    os.makedirs(os.path.dirname(OUTPUT_REFINED), exist_ok=True)
    merged.to_csv(OUTPUT_REFINED, index=False)
    # Also save a separate merged copy to avoid accidental overwrite in future runs
    merged.to_csv(OUTPUT_MERGED_COPY, index=False)
    print(f'Wrote merged & refined dataset to: {OUTPUT_REFINED} ({len(merged)} rows)')
    print(f'Also saved merged copy to: {OUTPUT_MERGED_COPY}')


if __name__ == '__main__':
    main()
