"""Loading, validation and feature construction for the HUE dataset.

File layout (Makonin, 2019): ``Residential_<id>.csv`` (date, hour, energy_kWh),
``Weather_<station>.csv`` (date, hour, temperature, humidity, pressure, weather),
``Holidays.csv`` and the fixed-width summary ``All_Residential.txt``. Hours are
local Pacific time; around daylight-saving changes an hour can be duplicated or
missing. ``Solar.csv`` is simulated (PVWatts) and is deliberately not used.

Everything here is deterministic and row-wise or strictly backward-looking in
time (lags), so it can run before the train/test split without leakage.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

ELECTRIC_HEAT = {"BHE", "IFRHE", "FPE", "HP", "GEOTH"}
GAS_HEAT = {"FAGF", "IFRHG", "FPG"}
AC = {"HP", "FAC", "PAC"}
HEAT_PUMP = {"HP", "GEOTH"}


# --------------------------------------------------------------------------- files
def find_files(raw_dir: Path, pattern: str) -> list[Path]:
    """Files matching ``pattern`` (without extension) as .csv or .tab, in any sub-folder."""
    out = []
    for ext in ("csv", "tab"):
        out += list(Path(raw_dir).rglob(f"{pattern}.{ext}"))
    return sorted(out)


def house_files(raw_dir: Path) -> dict[int, Path]:
    files = {}
    for p in find_files(raw_dir, "Residential_*"):
        m = re.fullmatch(r"Residential_(\d+)", p.stem)
        if m:
            files[int(m.group(1))] = p
    return dict(sorted(files.items()))


def read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if Path(path).suffix == ".tab" else ","
    df = pd.read_csv(path, sep=sep, dtype={"date": str})
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    return df


def validate_columns(df: pd.DataFrame, expected: list[str], name: str) -> list[str]:
    return [f"{name}: missing column '{c}'" for c in expected if c not in df.columns]


# ------------------------------------------------------------------------ metadata
def load_metadata(path: Path) -> pd.DataFrame:
    """Parse the fixed-width table at the top of All_Residential.txt."""
    lines = Path(path).read_text().splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("House"))
    dashes = lines[head + 1]
    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", dashes)]
    spans[-1] = (spans[-1][0], None)                     # last column runs to end of line
    names = lines[head].split()
    rows = []
    for ln in lines[head + 2:]:
        if not ln.strip() or ln.startswith("*"):
            break
        rows.append([ln[a:b].strip() if b else ln[a:].strip() for a, b in spans])
    meta = pd.DataFrame(rows, columns=names).replace("", np.nan)
    meta = meta.rename(columns={"House": "house", "FirstReading": "first_reading",
                                "LastReading": "last_reading", "Cover": "cover",
                                "HouseType": "house_type", "Facing": "facing",
                                "Region": "region", "RUs": "rental_units", "EVs": "ev_kwh",
                                "SN": "special_note", "HVAC": "hvac"})
    meta["house"] = meta["house"].astype(int)
    meta["cover"] = meta["cover"].astype(float)
    meta["rental_units"] = pd.to_numeric(meta["rental_units"], errors="coerce")
    meta["ev_kwh"] = pd.to_numeric(meta["ev_kwh"], errors="coerce").fillna(0.0)
    flags = meta["hvac"].apply(hvac_flags).apply(pd.Series)
    return pd.concat([meta, flags], axis=1)


def hvac_flags(hvac) -> dict:
    """Binary heating/cooling flags from the HVAC short codes (NaN when unknown)."""
    if not isinstance(hvac, str):
        return {k: np.nan for k in ["heat_electric", "heat_gas", "has_ac", "has_heat_pump"]}
    codes = set(re.findall(r"[A-Z]{2,}", hvac))
    return {"heat_electric": float(bool(codes & ELECTRIC_HEAT)),
            "heat_gas": float(bool(codes & GAS_HEAT)),
            "has_ac": float(bool(codes & AC)),
            "has_heat_pump": float(bool(codes & HEAT_PUMP))}


# ---------------------------------------------------------------------- time series
def add_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Build a local timestamp from ``date`` + ``hour``.

    HUE documents hours as 01-24 (hour 01 = the hour starting 00:00); the
    author's converter writes 00-23 for some files. Both are accepted.
    """
    hour = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")
    if hour.max() == 24 and hour.min() >= 1:
        hour = hour - 1
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["date"]) + pd.to_timedelta(hour.astype(float), unit="h")
    return out.dropna(subset=["timestamp"])


def to_hourly(df: pd.DataFrame, numeric: list[str], text: list[str] = ()) -> pd.DataFrame:
    """Collapse DST-duplicated hours (mean) and insert missing hours as NaN."""
    agg = {c: "mean" for c in numeric} | {c: "first" for c in text}
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = df.groupby("timestamp").agg(agg).sort_index()
    return out.asfreq("h")


def load_energy(path: Path) -> tuple[pd.Series, dict]:
    raw = add_timestamp(read_table(path))
    n_dup = int(raw["timestamp"].duplicated().sum())
    s = to_hourly(raw, ["energy_kWh"])["energy_kWh"]
    return s, {"raw_rows": len(raw), "dst_duplicates": n_dup}


def load_weather(path: Path) -> pd.DataFrame:
    raw = add_timestamp(read_table(path))
    return to_hourly(raw, config.WEATHER_NUMERIC, ["weather"])


def load_holidays(path: Path | None) -> set:
    if path is None:
        return set()
    df = read_table(path)
    date_col = next((c for c in df.columns if c.lower() == "date"), df.columns[0])
    if "holiday" in df.columns:
        df = df[df["holiday"].notna() & (df["holiday"].astype(str).str.strip() != "")]
    return set(pd.to_datetime(df[date_col]).dt.normalize())


# ----------------------------------------------------------------------- features
def house_features(house: int, energy: pd.Series, weather: pd.DataFrame | None,
                   holidays: set, meta: pd.Series | None, horizon: int = config.HORIZON_H,
                   weather_mode: str = "observed") -> pd.DataFrame:
    """One row per (house, hour) with features known ``horizon`` hours before.

    * target lags: horizon x {1, 2, 7} hours (e.g. 24 h, 48 h, 168 h);
    * mean of the 24 h window that ends ``horizon`` hours before the target;
    * mean of the same hour of day over the 7 days available at forecast time;
    * weather: ``observed`` = value at the target hour (perfect-forecast proxy),
      ``lagged`` = value ``horizon`` hours earlier, ``none`` = no weather;
    * calendar and static house attributes.
    """
    y = energy.asfreq("h")
    df = pd.DataFrame({config.TARGET: y})
    for m in config.LAGS_IN_HORIZON_MULTIPLES:
        df[f"lag_{m * horizon}h"] = y.shift(m * horizon)
    df["mean_24h_at_origin"] = y.shift(horizon).rolling(24, min_periods=12).mean()
    same_hour = [y.shift(horizon + 24 * k) for k in range(7)] if horizon % 24 == 0 else \
                [y.shift(horizon + k) for k in range(24)]
    df["same_hour_mean_7d"] = pd.concat(same_hour, axis=1).mean(axis=1)

    if weather is not None and weather_mode != "none":
        w = weather[config.WEATHER_NUMERIC].reindex(df.index)
        if weather_mode == "lagged":
            w = weather[config.WEATHER_NUMERIC].shift(horizon).reindex(df.index)
        df = df.join(w)

    idx = df.index
    df["hour_of_day"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["month"] = idx.month
    df["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["is_holiday"] = idx.normalize().isin(holidays).astype(int)

    for col in config.STATIC_NUMERIC + config.STATIC_NOMINAL:
        df[col] = meta[col] if meta is not None and col in meta else np.nan

    df = df.dropna(subset=[config.TARGET, "same_hour_mean_7d"])
    df.insert(0, "house", house)
    df.insert(1, "timestamp", df.index)
    return df.reset_index(drop=True)


def feature_columns(weather_mode: str = "observed",
                    horizon: int = config.HORIZON_H) -> tuple[list[str], list[str]]:
    """(numeric, nominal) feature names, in a fixed order."""
    lags = [f"lag_{m * horizon}h" for m in config.LAGS_IN_HORIZON_MULTIPLES]
    numeric = lags + ["mean_24h_at_origin", "same_hour_mean_7d"]
    if weather_mode != "none":
        numeric += config.WEATHER_NUMERIC
    numeric += config.CALENDAR_COLS + config.STATIC_NUMERIC
    return numeric, list(config.STATIC_NOMINAL)


# ---------------------------------------------------------------------- diagnostics
def diagnose_house(house: int, energy: pd.Series, info: dict) -> dict:
    e = energy.dropna()
    return {
        "house": house,
        "first": str(energy.index.min()), "last": str(energy.index.max()),
        "hours_expected": int(len(energy)), "hours_with_data": int(e.size),
        "coverage": round(e.size / max(len(energy), 1), 4),
        "missing_hours": int(energy.isna().sum()),
        "dst_duplicates": info.get("dst_duplicates", 0),
        "zero_readings": int((e == 0).sum()), "negative_readings": int((e < 0).sum()),
        "mean_kWh": round(float(e.mean()), 4), "std_kWh": round(float(e.std()), 4),
        "p99_9_kWh": round(float(e.quantile(0.999)), 4), "max_kWh": round(float(e.max()), 4),
    }
