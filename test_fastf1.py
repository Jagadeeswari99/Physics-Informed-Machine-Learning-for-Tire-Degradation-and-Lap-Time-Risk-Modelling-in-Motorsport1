import fastf1
import os

cache_dir = os.path.join(os.getcwd(), "f1_cache")
fastf1.Cache.enable_cache(cache_dir)

session = fastf1.get_session(2023, 'Bahrain', 'R')
session.load()

laps = session.laps
print(laps[['Driver', 'LapTime']].head())
