"""
TASK 4: Feature Engineering for Tire Degradation & Lap Time Prediction
Paper Section: Data Preprocessing, Feature Engineering, and Target Design

Objective:
    Transform raw synthetic lap data into ML-ready feature matrix with physics-informed
    derived features, standardization, and dual-target regression + classification labels.

Derived Features:

    1. Tire Degradation Index (TDI)
       - Quantifies progressive tire grip loss
       - Formula: normalized_tyre_life x compound_weight
       - Soft tires degrade faster (weight=1.2), hard tires slower (weight=0.8)
       - Ranges [0, 1] post-scaling
       - Justification: Real tire performance curves show non-linear degradation,
         with compound type significantly affecting rate of loss

    2. Aggressiveness Score
       - Multi-factor driver behavior metric
       - Components: brake intensity, throttle variability, lateral cornering stress
       - Formula: w1xnorm(brake) + w2xnorm(throttle) + w3xnorm(lateral_load)
       - Justification: Aggressive driving -> higher lap time via increased fatigue

    3. Speed Loss Rate
       - 3-lap rolling window of mean_speed change
       - Captures tire grip decay over short horizon
       - Justification: Speed reduction more sensitive short-term degradation indicator

    4. Fatigue Proxy
       - Interaction term: brake_events x tyre_life (scaled)
       - Captures cumulative fatigue effect
       - Justification: Fatigue accumulates multiplicatively over lap numbers

Feature Processing:
    - One-hot encoding for compound (Soft, Medium, Hard)
    - Standardization (?=0, ?=1) on continuous features
    - Target design:
        * Regression: lap_time (continuous)
        * Classification: lap_time risk (Low <95s, Medium 95-105s, High >105s)

"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Input/output paths
INPUT_CSV = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data',
    'synthetic',
    'synthetic_lap_data.csv'
)

OUTPUT_CSV = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data',
    'processed',
    'features.csv'
)

# Feature engineering parameters
COMPOUND_WEIGHTS = {
    'Soft': 1.2,      # Soft tires degrade faster
    'Medium': 1.0,    # Baseline
    'Hard': 0.8       # Hard tires degrade slower
}

# Aggressiveness score weights
AGGRESSIVENESS_WEIGHTS = {
    'brake_events': 0.4,
    'throttle_variance': 0.3,
    'lateral_load_proxy': 0.3
}

# Classification thresholds
LAP_TIME_THRESHOLDS = {
    'Low': 95.0,      # < 95s
    'Medium': 105.0   # 95-105s
    # High: > 105s
}

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def compute_tire_degradation_index(df: pd.DataFrame) -> np.ndarray:
    """
    Compute Tire Degradation Index (TDI).
    
    TDI = normalized_tyre_life x compound_weight
    
    Justification:
        - Normalized tyre_life captures progression through stint [0, 1]
        - Compound weight accounts for different degradation rates
        - Soft compounds degrade faster due to softer rubber compound
        - Hard compounds last longer but provide less grip per lap
    
    Parameters:
        df: DataFrame with 'tyre_life' and 'compound' columns
    
    Returns:
        TDI array [0, 1] after scaling
    """
    # Normalize tyre_life to [0, 1]
    tyre_life_min = df['tyre_life'].min()
    tyre_life_max = df['tyre_life'].max()
    tyre_life_normalized = (df['tyre_life'] - tyre_life_min) / (tyre_life_max - tyre_life_min)
    
    # Apply compound weighting
    compound_weight = df['compound'].map(COMPOUND_WEIGHTS)
    
    # TDI = normalized x weight
    tdi = tyre_life_normalized * compound_weight
    
    return tdi.values


def compute_aggressiveness_score(df: pd.DataFrame) -> np.ndarray:
    """
    Compute Aggressiveness Score from driver behavior metrics.
    
    Formula: w_brake x norm(brake_events) + w_throttle x norm(throttle_var) 
             + w_lateral x norm(lateral_load)
    
    Justification:
        - Brake events indicate high deceleration demand (aggressive stopping)
        - Throttle variance reflects erratic input (low smoothness)
        - Lateral load indicates aggressive cornering (high g-forces)
        - Weighted combination captures multi-dimensional aggressiveness
        - Higher aggressiveness -> higher fatigue -> longer lap times
    
    Parameters:
        df: DataFrame with brake_events, throttle_variance, lateral_load_proxy
    
    Returns:
        Aggressiveness score array [0, 1]
    """
    # Normalize each component to [0, 1]
    brake_norm = (df['brake_events'] - df['brake_events'].min()) / (
        df['brake_events'].max() - df['brake_events'].min()
    )
    throttle_norm = (df['throttle_variance'] - df['throttle_variance'].min()) / (
        df['throttle_variance'].max() - df['throttle_variance'].min()
    )
    lateral_norm = (df['lateral_load_proxy'] - df['lateral_load_proxy'].min()) / (
        df['lateral_load_proxy'].max() - df['lateral_load_proxy'].min()
    )
    
    # Weighted sum
    aggressiveness = (
        AGGRESSIVENESS_WEIGHTS['brake_events'] * brake_norm
        + AGGRESSIVENESS_WEIGHTS['throttle_variance'] * throttle_norm
        + AGGRESSIVENESS_WEIGHTS['lateral_load_proxy'] * lateral_norm
    )
    
    return aggressiveness.values


def compute_speed_loss_rate(df: pd.DataFrame, window: int = 3) -> np.ndarray:
    """
    Compute rolling speed loss rate (3-lap window).
    
    Justification:
        - Speed is most sensitive to tire grip loss
        - Rolling window [i-3:i] captures short-term degradation
        - Negative values = speed loss (expected with tire wear)
        - First few laps are NaN (no sufficient history)
    
    Parameters:
        df: DataFrame with 'mean_speed' column
        window: Rolling window size (default 3 laps)
    
    Returns:
        Speed loss rate array (NaN for first window-1 rows)
    """
    speed_loss = df['mean_speed'].rolling(window=window).apply(
        lambda x: x.iloc[-1] - x.iloc[0] if len(x) == window else np.nan,
        raw=False
    )
    
    return speed_loss.values


def compute_fatigue_proxy(df: pd.DataFrame) -> np.ndarray:
    """
    Compute Fatigue Proxy as interaction term.
    
    Formula: (brake_events x tyre_life) / normalization_factor
    
    Justification:
        - Fatigue accumulates multiplicatively, not additively
        - Interaction of brake intensity x duration captures cumulative load
        - Higher fatigue -> more brake compensation -> longer lap times
        - Scaled to meaningful range [0, 10]
    
    Parameters:
        df: DataFrame with 'brake_events' and 'tyre_life' columns
    
    Returns:
        Fatigue proxy array
    """
    fatigue = (df['brake_events'] * df['tyre_life']) / 100.0  # Normalize to reasonable scale
    
    return fatigue.values


def encode_compound(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode tire compound.
    
    Parameters:
        df: DataFrame with 'compound' column
    
    Returns:
        DataFrame with compound_Soft, compound_Medium, compound_Hard columns
    """
    compound_encoded = pd.get_dummies(df['compound'], prefix='compound')
    return compound_encoded


def create_lap_time_risk_class(lap_times: np.ndarray) -> np.ndarray:
    """
    Create classification target: lap time risk classes.
    
    Classes:
        - Low: lap_time < 95.0 seconds (good pace)
        - Medium: 95.0 <= lap_time <= 105.0 seconds (normal)
        - High: lap_time > 105.0 seconds (poor pace / tire degradation)
    
    Justification:
        - Classification allows for threshold-based decision-making
        - Useful for pit strategy (when to pit based on pace)
        - Imbalanced classes reflect real race data distribution
    
    Parameters:
        lap_times: Array of lap times in seconds
    
    Returns:
        Array of class labels ('Low', 'Medium', 'High')
    """
    risk_classes = np.empty(len(lap_times), dtype=object)
    
    risk_classes[lap_times < LAP_TIME_THRESHOLDS['Low']] = 'Low'
    risk_classes[(lap_times >= LAP_TIME_THRESHOLDS['Low']) & 
                 (lap_times <= LAP_TIME_THRESHOLDS['Medium'])] = 'Medium'
    risk_classes[lap_times > LAP_TIME_THRESHOLDS['Medium']] = 'High'
    
    return risk_classes


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("TASK 4: Feature Engineering for ML Pipeline")
    print("="*80)
    
    # ========================================================================
    # Load synthetic data
    # ========================================================================
    print(f"\n[1] Loading synthetic dataset...")
    try:
        df_raw = pd.read_csv(INPUT_CSV)
        print(f"    [OK] Loaded {len(df_raw)} laps with {len(df_raw.columns)} raw features")
        print(f"    Raw features: {list(df_raw.columns)}")
    except Exception as e:
        print(f"    [ERROR] Error loading data: {e}")
        return
    
    # ========================================================================
    # Compute derived features
    # ========================================================================
    print(f"\n[2] Computing physics-informed derived features...")
    
    df_engineered = df_raw.copy()
    
    # (a) Tire Degradation Index
    tdi = compute_tire_degradation_index(df_raw)
    df_engineered['tire_degradation_index'] = tdi
    print(f"    [OK] Tire Degradation Index (TDI)")
    print(f"       Range: [{tdi.min():.3f}, {tdi.max():.3f}]")
    print(f"       Mean: {tdi.mean():.3f}")
    
    # (b) Aggressiveness Score
    agg_score = compute_aggressiveness_score(df_raw)
    df_engineered['aggressiveness_score'] = agg_score
    print(f"    [OK] Aggressiveness Score")
    print(f"       Range: [{agg_score.min():.3f}, {agg_score.max():.3f}]")
    print(f"       Mean: {agg_score.mean():.3f}")
    
    # (c) Speed Loss Rate
    speed_loss = compute_speed_loss_rate(df_raw)
    df_engineered['speed_loss_rate'] = speed_loss
    print(f"    [OK] Speed Loss Rate (3-lap rolling)")
    print(f"       Range: [{np.nanmin(speed_loss):.3f}, {np.nanmax(speed_loss):.3f}] km/h")
    print(f"       Mean: {np.nanmean(speed_loss):.3f} km/h")
    
    # (d) Fatigue Proxy
    fatigue_px = compute_fatigue_proxy(df_raw)
    df_engineered['fatigue_proxy'] = fatigue_px
    print(f"    [OK] Fatigue Proxy (brake x tyre_life)")
    print(f"       Range: [{fatigue_px.min():.3f}, {fatigue_px.max():.3f}]")
    print(f"       Mean: {fatigue_px.mean():.3f}")
    
    # ========================================================================
    # One-hot encode compound
    # ========================================================================
    print(f"\n[3] One-hot encoding tire compound...")
    compound_encoded = encode_compound(df_raw)
    df_engineered = pd.concat([df_engineered, compound_encoded], axis=1)
    print(f"    [OK] Created columns: {list(compound_encoded.columns)}")
    
    # ========================================================================
    # Create target variables
    # ========================================================================
    print(f"\n[4] Creating target variables...")
    
    # Regression target
    y_regression = df_engineered['lap_time'].copy()
    print(f"    [OK] Regression target (lap_time)")
    print(f"       Range: [{y_regression.min():.2f}, {y_regression.max():.2f}] seconds")
    print(f"       Mean: {y_regression.mean():.2f} seconds")
    
    # Classification target
    y_classification = create_lap_time_risk_class(y_regression.values)
    df_engineered['lap_time_risk_class'] = y_classification
    print(f"    [OK] Classification target (lap_time_risk_class)")
    class_counts = pd.Series(y_classification).value_counts()
    for cls, cnt in class_counts.items():
        print(f"       {cls}: {cnt} laps ({cnt/len(y_classification)*100:.1f}%)")
    
    # ========================================================================
    # Select features for ML
    # ========================================================================
    print(f"\n[5] Preparing feature matrix...")
    
    # Drop raw columns that are not features (lap_number, raw predictors from encoding)
    drop_cols = [
        'lap_number',
        'compound',  # Replaced by one-hot encoded versions
        'lap_time'   # Regression target
    ]
    
    X = df_engineered.drop(columns=drop_cols)
    
    # Identify continuous features for standardization
    continuous_features = [
        'tyre_life', 'mean_speed', 'brake_events', 'throttle_variance',
        'lateral_load_proxy', 'tire_degradation_index', 'aggressiveness_score',
        'speed_loss_rate', 'fatigue_proxy'
    ]
    
    print(f"    [OK] Continuous features ({len(continuous_features)}): {continuous_features}")
    
    categorical_features = [col for col in X.columns if col.startswith('compound_')]
    print(f"    [OK] Categorical features ({len(categorical_features)}): {categorical_features}")
    
    # ========================================================================
    # Standardize continuous features
    # ========================================================================
    print(f"\n[6] Standardizing continuous features...")
    
    scaler = StandardScaler()
    X_continuous = X[continuous_features].copy()
    
    # Handle NaN values in speed_loss_rate (first few laps)
    X_continuous['speed_loss_rate'] = X_continuous['speed_loss_rate'].fillna(
        X_continuous['speed_loss_rate'].mean()
    )
    
    X_scaled = scaler.fit_transform(X_continuous)
    X[continuous_features] = X_scaled
    
    print(f"    [OK] Standardized {len(continuous_features)} features")
    print(f"    Mean of scaled features: {X[continuous_features].mean().mean():.6f}")
    print(f"    Std of scaled features: {X[continuous_features].std().mean():.6f}")
    
    # ========================================================================
    # Compute correlations with lap time
    # ========================================================================
    print(f"\n[7] Feature correlations with lap_time:")
    # Only compute correlations for continuous/numeric features
    X_numeric = X[continuous_features + categorical_features]
    correlations = X_numeric.corrwith(y_regression).sort_values(ascending=False)
    print("\n    Derived Features:")
    derived_features = ['tire_degradation_index', 'aggressiveness_score', 
                        'speed_loss_rate', 'fatigue_proxy']
    for feat in derived_features:
        if feat in correlations.index:
            print(f"       {feat:30s} -> {correlations[feat]:+.4f}")
    
    print("\n    Original Features:")
    original_features = [f for f in correlations.index if f not in derived_features 
                         and not f.startswith('compound_')]
    for feat in original_features[:5]:
        print(f"       {feat:30s} -> {correlations[feat]:+.4f}")
    
    print("\n    Compound Encoding:")
    compound_features = [f for f in correlations.index if f.startswith('compound_')]
    for feat in compound_features:
        print(f"       {feat:30s} -> {correlations[feat]:+.4f}")
    
    # ========================================================================
    # Create output dataframe with all features + targets
    # ========================================================================
    print(f"\n[8] Creating output dataframe...")
    
    df_output = X.copy()
    df_output['lap_time_regression'] = y_regression
    df_output['lap_time_risk_class'] = y_classification
    
    print(f"    [OK] Output shape: {df_output.shape}")
    print(f"    [OK] Columns ({len(df_output.columns)}): {list(df_output.columns)}")
    
    # Display sample
    print(f"\n[9] Sample of engineered features (first 10 rows):")
    display_cols = [
        'tyre_life', 'tire_degradation_index', 'aggressiveness_score',
        'speed_loss_rate', 'fatigue_proxy', 'compound_Soft', 'compound_Medium',
        'lap_time_regression', 'lap_time_risk_class'
    ]
    print(df_output[display_cols].head(10).to_string())
    
    print(f"\n[10] Sample of engineered features (last 10 rows):")
    print(df_output[display_cols].tail(10).to_string())
    
    # ========================================================================
    # Save to CSV
    # ========================================================================
    print(f"\n[11] Saving engineered features...")
    try:
        df_output.to_csv(OUTPUT_CSV, index=False)
        file_size = os.path.getsize(OUTPUT_CSV)
        print(f"    [OK] Saved to: {OUTPUT_CSV}")
        print(f"    File size: {file_size} bytes")
    except Exception as e:
        print(f"    [ERROR] Error saving: {e}")
        return
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*80)
    print("FEATURE ENGINEERING SUMMARY")
    print("="*80)
    print(f"""
    Raw Features (8):
        lap_number, tyre_life, compound, mean_speed, brake_events,
        throttle_variance, lateral_load_proxy, lap_time

    Derived Features (4):
        1. tire_degradation_index    (compound-weighted tire progression)
        2. aggressiveness_score      (weighted brake, throttle, lateral load)
        3. speed_loss_rate           (3-lap rolling speed change)
        4. fatigue_proxy             (brake x tyre_life interaction)

    Engineered Features (17):
        9 continuous (standardized)
        3 categorical (one-hot encoded)
        1 regression target (lap_time)
        1 classification target (lap_time_risk_class)

    Regression Target:
        - Continuous lap_time [92.0, 110.0] seconds

    Classification Target:
        - Low:    < 95.0s (optimal pace)
        - Medium: 95-105s (normal)
        - High:   > 105s (degraded pace)

    Ready for Model Training (TASK 5)
    """)
    
    print("="*80)
    print("TASK 4 COMPLETE\n")


if __name__ == "__main__":
    main()
