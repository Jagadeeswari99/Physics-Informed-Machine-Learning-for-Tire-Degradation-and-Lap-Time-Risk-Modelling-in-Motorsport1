"""
TASK 2: Real Telemetry Inspection Using FastF1
Paper Section: Data Acquisition and Validation

Objective:
    Inspect real Formula 1 telemetry data to understand lap-level and driver behavior patterns.
    This script is used ONLY for validation and informed synthetic data design, NOT for model training.

Why FastF1 is for validation only:
    - FastF1 provides real telemetry but limited to ~20 races per season with missing drivers
    - Model training on real data creates overfitting to specific circuits and drivers
    - Our research aims for generalizable tire degradation patterns
    - Synthetic data allows controlled isolation of tire degradation effects
    - Real data validates that synthetic distributions are realistic

How this informs synthetic design:
    - Extract realistic ranges for speed, braking intensity, throttle behavior
    - Understand tire life progression (soft/medium/hard compounds)
    - Identify lap time degradation trends
    - Benchmark aggressiveness patterns


"""

import os
import pandas as pd
import fastf1

# ============================================================================
# CONFIGURATION
# ============================================================================

# Enable FastF1 cache for reproducibility (already set up in f1_cache/)
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', 'f1_cache')
fastf1.Cache.set_cache_folder(CACHE_DIR)

# Session parameters
SEASON = 2023
RACE = "Bahrain"
SESSION_TYPE = "Race"
DRIVER_CODE = "VER"  # Max Verstappen

OUTPUT_CSV = os.path.join(
    os.path.dirname(__file__), 
    '..', 
    'data', 
    'raw', 
    'fastf1_sample.csv'
)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("TASK 2: Real F1 Telemetry Inspection (FastF1)")
    print("="*80)
    
    # Load session
    print(f"\n[1] Loading {SEASON} {RACE} {SESSION_TYPE} session...")
    try:
        session = fastf1.get_session(SEASON, RACE, SESSION_TYPE)
        session.load()
        print(f"    [OK] Session loaded successfully")
    except Exception as e:
        print(f"    [ERROR] Error loading session: {e}")
        return
    
    # ========================================================================
    # Extract lap-level data
    # ========================================================================
    print(f"\n[2] Extracting lap-level data for driver {DRIVER_CODE}...")
    
    try:
        # Get laps for the selected driver
        laps = session.laps.pick_driver(DRIVER_CODE)
        print(f"    [OK] Retrieved {len(laps)} laps")
        
        # Print available lap columns
        print(f"\n    Available lap-level columns ({len(laps.columns)} total):")
        for col in sorted(laps.columns):
            print(f"        - {col}")
        
    except Exception as e:
        print(f"    [ERROR] Error extracting laps: {e}")
        return
    
    # ========================================================================
    # Extract telemetry for one lap
    # ========================================================================
    print(f"\n[3] Extracting telemetry for one representative lap...")
    
    try:
        # Select a mid-race lap (less affected by initial setup, not the last lap)
        selected_lap_idx = len(laps) // 2
        selected_lap = laps.iloc[selected_lap_idx]
        
        print(f"    Selected lap #{selected_lap['LapNumber']}")
        print(f"    Lap time: {selected_lap['LapTime']}")
        print(f"    Tire compound: {selected_lap['Compound']}")
        print(f"    Tire age: {selected_lap['TyreLife']} laps")
        
        # Extract telemetry
        telemetry = selected_lap.get_telemetry()
        print(f"    [OK] Retrieved telemetry with {len(telemetry)} data points")
        
        # Print available telemetry columns
        print(f"\n    Available telemetry columns ({len(telemetry.columns)} total):")
        for col in sorted(telemetry.columns):
            print(f"        - {col}")
            
    except Exception as e:
        print(f"    [ERROR] Error extracting telemetry: {e}")
        return
    
    # ========================================================================
    # Create lap-level summary
    # ========================================================================
    print(f"\n[4] Creating lap-level summary dataframe...")
    
    try:
        # Select relevant columns and convert lap times to seconds
        summary_data = []
        
        for idx, lap in laps.iterrows():
            # Convert lap time to seconds (timedelta -> float)
            lap_time_seconds = None
            if pd.notna(lap['LapTime']):
                lap_time_seconds = lap['LapTime'].total_seconds()
            
            summary_data.append({
                'lap_number': int(lap['LapNumber']),
                'tyre_life': int(lap['TyreLife']) if pd.notna(lap['TyreLife']) else None,
                'compound': lap['Compound'],
                'lap_time_seconds': lap_time_seconds
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        print(f"    [OK] Created summary with {len(summary_df)} laps")
        print(f"\n    Summary dataframe shape: {summary_df.shape}")
        print(f"    Columns: {list(summary_df.columns)}")
        
        print(f"\n    First 5 laps:")
        print(summary_df.head().to_string(index=False))
        
        print(f"\n    Summary statistics:")
        print(summary_df[['tyre_life', 'lap_time_seconds']].describe().to_string())
        
    except Exception as e:
        print(f"    [ERROR] Error creating summary: {e}")
        return
    
    # ========================================================================
    # Save to CSV
    # ========================================================================
    print(f"\n[5] Saving summary to CSV...")
    
    try:
        summary_df.to_csv(OUTPUT_CSV, index=False)
        print(f"    [OK] Saved to: {OUTPUT_CSV}")
        print(f"    File size: {os.path.getsize(OUTPUT_CSV)} bytes")
        
    except Exception as e:
        print(f"    [ERROR] Error saving CSV: {e}")
        return
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*80)
    print("VALIDATION INSIGHTS (for synthetic data design):")
    print("="*80)
    print(f"""
    1. Tire Life Range: {summary_df['tyre_life'].min():.0f} - {summary_df['tyre_life'].max():.0f} laps
    2. Lap Time Range: {summary_df['lap_time_seconds'].min():.2f} - {summary_df['lap_time_seconds'].max():.2f} seconds
    3. Lap Time Degradation: {(summary_df['lap_time_seconds'].max() - summary_df['lap_time_seconds'].min()):.2f} seconds over race
    4. Tire Compounds Used: {summary_df['compound'].unique()}
    5. Sample Size: {len(summary_df)} laps
    
    These ranges and patterns inform synthetic dataset generation to ensure
    realistic physical relationships between tire degradation and lap time.
    """)
    
    print("="*80)
    print("TASK 2 COMPLETE\n")


if __name__ == "__main__":
    main()
