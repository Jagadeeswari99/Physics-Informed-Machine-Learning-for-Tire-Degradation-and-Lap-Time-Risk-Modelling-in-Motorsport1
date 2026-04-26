"""
Collect real lap summaries from FastF1 across a season.

Saves harmonized lap-level summaries to data/raw/fastf1_real_laps.csv

Defaults to SEASON=2023 and SAMPLE_SIZE=300. Iterates races until sample filled.
"""

import os
import pandas as pd
import fastf1
from fastf1.core import Laps

# Configuration
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', 'f1_cache')
try:
    fastf1.Cache.set_cache_folder(CACHE_DIR)
except Exception:
    try:
        # fallback to alternative attribute name
        fastf1.cache.set_cache_folder(CACHE_DIR)
    except Exception:
        pass

SEASON = 2023
SESSION_TYPE = 'Race'
SAMPLE_SIZE = 300
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'fastf1_real_laps.csv')


def summarize_lap(lap) -> dict:
    # Basic fields
    lap_time = None
    if pd.notna(lap['LapTime']):
        lap_time = lap['LapTime'].total_seconds()

    tyre_life = int(lap['TyreLife']) if pd.notna(lap['TyreLife']) else None
    compound = lap['Compound'] if pd.notna(lap['Compound']) else None
    lap_number = int(lap['LapNumber'])

    # Telemetry-derived proxies (best-effort)
    mean_speed = None
    brake_events = None
    throttle_variance = None
    lateral_load_proxy = None

    try:
        tel = lap.get_telemetry().dropna(axis=1, how='all')
        if 'Speed' in tel.columns:
            mean_speed = tel['Speed'].mean()
        if 'Brake' in tel.columns:
            # Brake may be boolean or numeric force; count brake>0 events
            brake_events = int((tel['Brake'] > 0).sum())
        if 'Throttle' in tel.columns:
            throttle_variance = float(tel['Throttle'].var())
        # Lateral proxy: use lateral acceleration if available, else use lateral component of speed changes
        if 'Lat' in tel.columns:
            lateral_load_proxy = float(tel['Lat'].abs().mean())
        elif 'LatAccel' in tel.columns:
            lateral_load_proxy = float(tel['LatAccel'].abs().mean())
    except Exception:
        pass

    return {
        'lap_number': lap_number,
        'tyre_life': tyre_life,
        'compound': compound,
        'mean_speed': mean_speed,
        'brake_events': brake_events,
        'throttle_variance': throttle_variance,
        'lateral_load_proxy': lateral_load_proxy,
        'lap_time': lap_time,
        'driver': lap['DriverNumber'] if 'DriverNumber' in lap.index else lap.get('Driver', None),
        'driver_code': lap['Driver'] if 'Driver' in lap.index else None,
        'event': lap.name[0] if isinstance(lap.name, tuple) and len(lap.name) > 0 else None
    }


def collect_sample(sample_size=SAMPLE_SIZE):
    print(f"Collecting up to {sample_size} laps from FastF1 SEASON={SEASON}...")
    collected = []

    schedule = fastf1.get_event_schedule(SEASON)
    for _, ev in schedule.iterrows():
        event_name = ev['EventName']
        try:
            session = fastf1.get_session(SEASON, event_name, SESSION_TYPE)
            session.load()
        except Exception:
            continue

        try:
            laps = session.laps
            for _, lap in laps.iterrows():
                if len(collected) >= sample_size:
                    break
                summarized = summarize_lap(lap)
                collected.append(summarized)
        except Exception:
            continue

        if len(collected) >= sample_size:
            break

    df = pd.DataFrame(collected)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} laps to {OUTPUT_CSV}")
    return df


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    collect_sample()
