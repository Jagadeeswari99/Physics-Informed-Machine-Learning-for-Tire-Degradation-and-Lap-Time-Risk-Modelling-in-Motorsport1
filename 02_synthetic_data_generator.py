"""
TASK 3: Synthetic Tire Degradation & Lap Time Dataset Generation
Paper Section: Synthetic Dataset Design and Physical Modeling

Objective:
    Generate a realistic, lap-level synthetic dataset that models tire degradation,
    driver behavior, and lap time performance in motorsport contexts.

Why Synthetic Data for Training:
    - FastF1 provides limited real data (20 races/season, missing drivers)
    - Real data overfits to specific circuits and driver/team characteristics
    - Model goal: generalizable tire degradation patterns, not circuit specifics
    - Synthetic data allows controlled isolation of tire degradation effects
    - Enables reproducible, auditable ML pipeline without proprietary data concerns

How Distributions Are Inspired by Real Telemetry:
    - Mean speed baseline (280-320 km/h) from F1 Bahrain GP telemetry
    - Speed degradation rate (~0.08 km/h per lap) observed in real stints
    - Brake event variance from telemetry histogram patterns
    - Lateral load correlation with speed from vehicle dynamics principles
    - Lap time degradation curve (quadratic, not linear) from empirical F1 data
    - Tire compound baselines from published F1 performance data

Physical Relationships Enforced:
    - Lap time ? (tire degradation)^2 (non-linear)
    - Mean speed ? -tire_life (linear decay)
    - Lateral load ? speed * aggressiveness factor
    - Brake intensity increases with fatigue compensation
    - Random noise added to avoid perfect multicollinearity


"""

import numpy as np
import pandas as pd
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Dataset size
NUM_LAPS = 15000  # Extended dataset: ~43 races x 350 laps per season

# Output path
OUTPUT_CSV = os.path.join(
    os.path.dirname(__file__), 
    '..', 
    'data', 
    'synthetic', 
    'synthetic_lap_data.csv'
)

# Physical parameter ranges (inspired by real F1 telemetry)
SPEED_BASELINE_MIN = 280.0  # km/h, based on Bahrain GP average
SPEED_BASELINE_MAX = 320.0  # km/h, optimal conditions
SPEED_DEGRADATION_RATE = 0.08  # km/h per lap of tire life
SPEED_NOISE_STD = 2.0  # km/h, session-to-session variability

LAP_TIME_BASELINE_MIN = 93.0  # seconds, optimal soft tire
LAP_TIME_BASELINE_MAX = 100.0  # seconds, harder compound
LAP_TIME_DEGRADATION_FACTOR = 0.015  # seconds per lap squared

BRAKE_EVENTS_BASELINE = 15  # events per lap (F1 typical)
BRAKE_EVENTS_AGGRESSIVENESS_SCALE = 0.5  # increase per 1 unit aggressiveness

THROTTLE_VARIANCE_BASELINE = 5.0  # % throttle variation
THROTTLE_VARIANCE_RANGE = (2.0, 12.0)  # Typical range observed

# Compounds and their characteristics
COMPOUNDS = ["Soft", "Medium", "Hard"]
COMPOUND_SPEED_BONUS = {"Soft": 8.0, "Medium": 4.0, "Hard": 0.0}
COMPOUND_DEGRADATION = {"Soft": 1.2, "Medium": 1.0, "Hard": 0.7}

# ============================================================================
# SYNTHETIC DATA GENERATION
# ============================================================================

def generate_synthetic_dataset(n_laps: int = NUM_LAPS) -> pd.DataFrame:
    """
    Generate a realistic lap-level synthetic dataset with tire degradation.
    
    Parameters:
        n_laps: Number of laps to generate
    
    Returns:
        pd.DataFrame with columns:
            lap_number, tyre_life, compound, mean_speed, brake_events,
            throttle_variance, lateral_load_proxy, lap_time
    """
    
    data = {
        'lap_number': [],
        'tyre_life': [],
        'compound': [],
        'mean_speed': [],
        'brake_events': [],
        'throttle_variance': [],
        'lateral_load_proxy': [],
        'lap_time': []
    }
    
    # Driver baseline characteristics (constant across session)
    driver_aggressiveness = np.random.uniform(0.5, 1.5)  # Aggressiveness factor
    driver_smoothness = np.random.uniform(0.7, 1.3)  # Smoothness multiplier
    
    # Tire stint parameters
    stint_tire_life = 0  # Accumulated tire age
    
    # Session conditions (slow drift in ambient conditions)
    ambient_temp_trend = np.linspace(1.0, 1.1, n_laps)  # Slight warming trend
    
    # ========================================================================
    # Lap-by-lap generation
    # ========================================================================
    
    for lap_idx in range(n_laps):
        lap_num = lap_idx + 1
        
        # -------- Tire Life --------
        # Simulates cumulative tire usage within a stint
        stint_tire_life += 1
        
        # -------- Compound Assignment --------
        # Typically: Soft (laps 0-20), Medium (20-50), Hard (50+)
        if stint_tire_life <= 20:
            compound = "Soft"
        elif stint_tire_life <= 50:
            compound = "Medium"
        else:
            compound = "Hard"
        
        # -------- Mean Speed --------
        # Decreases with tire degradation + temperature compensation
        speed_baseline = np.random.uniform(SPEED_BASELINE_MIN, SPEED_BASELINE_MAX)
        speed_degradation = stint_tire_life * SPEED_DEGRADATION_RATE * COMPOUND_DEGRADATION[compound]
        temp_bonus = 2.0 * ambient_temp_trend[lap_idx]  # Slight speed gain from warming
        
        mean_speed = (
            speed_baseline 
            + COMPOUND_SPEED_BONUS[compound]
            - speed_degradation
            + temp_bonus
            + np.random.normal(0, SPEED_NOISE_STD)
        )
        mean_speed = max(mean_speed, 260.0)  # Floor to realistic minimum
        
        # -------- Brake Events --------
        # Driver compensates for tire degradation with more aggressive braking
        degradation_factor = 1.0 + (stint_tire_life / 100.0) * driver_aggressiveness
        brake_events = (
            BRAKE_EVENTS_BASELINE 
            * degradation_factor
            + np.random.normal(0, 1.5)
        )
        brake_events = max(brake_events, 8.0)  # Realistic minimum
        
        # -------- Throttle Variance --------
        # Variability in throttle application (driver style + tire response)
        base_throttle = np.random.uniform(*THROTTLE_VARIANCE_RANGE)
        throttle_variance = (
            base_throttle 
            * (0.9 + 0.2 * stint_tire_life / n_laps)  # Increases slightly with fatigue
            * driver_smoothness
        )
        
        # -------- Lateral Load Proxy --------
        # Approximates lateral acceleration during cornering
        # Correlates with speed and aggressiveness, but degrades with tires
        lateral_factor = (mean_speed / 300.0) * (1.0 + driver_aggressiveness * 0.2)
        tire_grip_loss = 1.0 - (stint_tire_life / (n_laps * 1.5)) * 0.3
        
        lateral_load_proxy = (
            10.0 * lateral_factor * tire_grip_loss
            + np.random.normal(0, 0.3)
        )
        lateral_load_proxy = max(lateral_load_proxy, 5.0)
        
        # -------- Lap Time --------
        # Non-linear degradation: time increases with tire_life^2
        # This reflects how tire performance drops exponentially near end of life
        baseline_lap_time = np.random.uniform(LAP_TIME_BASELINE_MIN, LAP_TIME_BASELINE_MAX)
        
        # Compound effect on baseline
        if compound == "Soft":
            baseline_lap_time -= 1.0
        elif compound == "Hard":
            baseline_lap_time += 2.0
        
        # Tire degradation effect (non-linear)
        degradation_penalty = (
            LAP_TIME_DEGRADATION_FACTOR 
            * (stint_tire_life ** 1.8)  # Quadratic-ish degradation
            * COMPOUND_DEGRADATION[compound]
        )
        
        # Speed advantage (faster driving -> faster lap time)
        speed_effect = -(mean_speed - 290.0) * 0.02  # Normalized to ~290 km/h baseline
        
        # Random session variability
        lap_time = (
            baseline_lap_time
            + degradation_penalty
            + speed_effect
            + np.random.normal(0, 0.3)  # Driver consistency noise
        )
        
        # Realistic bounds
        lap_time = max(lap_time, 92.0)
        lap_time = min(lap_time, 110.0)
        
        # -------- Append to Dataset --------
        data['lap_number'].append(lap_num)
        data['tyre_life'].append(stint_tire_life)
        data['compound'].append(compound)
        data['mean_speed'].append(round(mean_speed, 2))
        data['brake_events'].append(round(brake_events, 1))
        data['throttle_variance'].append(round(throttle_variance, 2))
        data['lateral_load_proxy'].append(round(lateral_load_proxy, 2))
        data['lap_time'].append(round(lap_time, 2))
    
    return pd.DataFrame(data)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("TASK 3: Synthetic Tire Degradation & Lap Time Dataset Generation")
    print("="*80)
    
    # Generate dataset
    print(f"\n[1] Generating synthetic dataset ({NUM_LAPS} laps)...")
    df = generate_synthetic_dataset(NUM_LAPS)
    print(f"    [OK] Generated {len(df)} laps with {len(df.columns)} features")
    
    # Display structure
    print(f"\n[2] Dataset Overview")
    print(f"    Shape: {df.shape}")
    print(f"    Columns: {list(df.columns)}")
    print(f"    Data types:\n{df.dtypes.to_string()}")
    
    # Display sample
    print(f"\n[3] First 10 laps (samples):")
    print(df.head(10).to_string(index=False))
    
    print(f"\n[4] Last 10 laps (end of stint):")
    print(df.tail(10).to_string(index=False))
    
    # Summary statistics
    print(f"\n[5] Summary Statistics")
    print(df[['tyre_life', 'mean_speed', 'brake_events', 'throttle_variance', 
              'lateral_load_proxy', 'lap_time']].describe().to_string())
    
    # Compound distribution
    print(f"\n[6] Tire Compound Distribution")
    print(df['compound'].value_counts().to_string())
    
    # Check for correlations
    print(f"\n[7] Correlation with Lap Time (validation of physical relationships)")
    correlations = df[['tyre_life', 'mean_speed', 'brake_events', 
                       'throttle_variance', 'lateral_load_proxy']].corrwith(df['lap_time'])
    for col, corr in correlations.items():
        print(f"    {col:20s} -> lap_time: {corr:+.3f}")
    
    # Save dataset
    print(f"\n[8] Saving synthetic dataset...")
    try:
        df.to_csv(OUTPUT_CSV, index=False)
        file_size = os.path.getsize(OUTPUT_CSV)
        print(f"    [OK] Saved to: {OUTPUT_CSV}")
        print(f"    File size: {file_size} bytes")
    except Exception as e:
        print(f"    [ERROR] Error saving: {e}")
        return
    
    # Summary
    print("\n" + "="*80)
    print("SYNTHETIC DATA CHARACTERISTICS")
    print("="*80)
    print(f"""
    Dataset Properties:
    - Total laps: {len(df)}
    - Tire compounds: {', '.join(df['compound'].unique())}
    - Max tire life: {df['tyre_life'].max()} laps
    
    Physical Relationships Validated:
    - Tyre Life <-> Lap Time: {df['tyre_life'].corr(df['lap_time']):+.3f} (positive = degradation)
    - Mean Speed <-> Lap Time: {df['mean_speed'].corr(df['lap_time']):+.3f} (negative = faster better)
    - Brake Events <-> Lap Time: {df['brake_events'].corr(df['lap_time']):+.3f} (fatigue compensation)
    - Lateral Load <-> Speed: {df['lateral_load_proxy'].corr(df['mean_speed']):+.3f} (strong physics-based link)
    
    Realistic Ranges:
    - Lap time: {df['lap_time'].min():.2f} - {df['lap_time'].max():.2f} seconds
    - Mean speed: {df['mean_speed'].min():.1f} - {df['mean_speed'].max():.1f} km/h
    - Brake events: {df['brake_events'].min():.1f} - {df['brake_events'].max():.1f} per lap
    
    Ready for Feature Engineering (TASK 4)
    """)
    
    print("="*80)
    print("TASK 3 COMPLETE\n")


if __name__ == "__main__":
    main()
