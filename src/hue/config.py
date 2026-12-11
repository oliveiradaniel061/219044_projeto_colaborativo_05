"""Project-wide paths and constants for the HUE study."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_TABLES = ROOT / "results" / "tables"
RESULTS_FIGURES = ROOT / "results" / "figures"

PROCESSED_FILE = DATA_PROCESSED / "dataset.csv.gz"
PROCESSED_META = DATA_PROCESSED / "dataset_meta.json"

SEED = 42

# HUE - Hourly Usage of Energy dataset (Makonin, 2019).
DATASET_DOI = "10.7910/DVN/N3HGRN"
PAPER_DOI = "10.1016/j.dib.2019.103744"
DATAVERSE_API_URL = ("https://dataverse.harvard.edu/api/datasets/:persistentId/"
                     f"?persistentId=doi:{DATASET_DOI}")
DATAVERSE_FILE_URL = "https://dataverse.harvard.edu/api/access/datafile/{id}?format=original"
CITATION = ("Makonin, S. (2019). HUE: The hourly usage of energy dataset for buildings "
            "in British Columbia. Data in Brief, 23, 103744. doi:10.1016/j.dib.2019.103744. "
            "Data: Harvard Dataverse, doi:10.7910/DVN/N3HGRN")

# Expected columns of each HUE file type (Makonin, 2019, Section 2).
ENERGY_COLUMNS = ["date", "hour", "energy_kWh"]
WEATHER_COLUMNS = ["date", "hour", "temperature", "humidity", "pressure", "weather"]

# Default forecasting set-up: day-ahead (24 h) hourly consumption per house.
HORIZON_H = 24
# Lags of the target are always >= horizon, so no value unknown at forecast time is used.
LAGS_IN_HORIZON_MULTIPLES = [1, 2, 7]          # -> 24 h, 48 h, 168 h for a 24 h horizon

WEATHER_NUMERIC = ["temperature", "humidity", "pressure"]
CALENDAR_COLS = ["hour_of_day", "day_of_week", "month", "doy_sin", "doy_cos",
                 "is_weekend", "is_holiday"]
STATIC_NUMERIC = ["rental_units", "ev_kwh", "heat_electric", "heat_gas", "has_ac",
                  "has_heat_pump"]
STATIC_NOMINAL = ["house_type", "facing", "region"]

# Columns kept for splitting / bookkeeping, never used as features.
ID_COLS = ["house", "timestamp"]
TARGET = "energy_kWh"
# Leakage guard: these must never be features.
FORBIDDEN_FEATURES = ["energy_kWh", "house", "timestamp", "cover"]
