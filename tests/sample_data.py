"""Write small *fake* files in the HUE layout, for tests only (never for analysis).

Consumption follows a daily pattern plus noise; one DST-duplicated hour and a few
missing readings are inserted so the edge cases of the loaders are exercised.
The summary table is the real All_Residential.txt from the HUE GitHub repository.
"""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def write_sample(raw_dir: Path, houses=(1, 3, 15), days: int = 40, seed: int = 0,
                 energy_hours_1_24: bool = False) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2016-10-20", periods=24 * days, freq="h")
    for h in houses:
        hours = np.asarray(ts.hour)
        e = 0.4 + 0.02 * h + 0.4 * np.clip(np.sin(2 * np.pi * (hours - 7) / 24), 0, None) \
            + rng.gamma(2, 0.1, len(ts))
        df = pd.DataFrame({"date": ts.strftime("%Y-%m-%d"),
                           "hour": ts.hour + (1 if energy_hours_1_24 else 0),
                           "energy_kWh": e.round(3)})
        df.loc[[i for i in (30, 31, 400) if i < len(df)], "energy_kWh"] = np.nan  # missing
        k = min(24 * 16 + 1, len(df) - 2)                         # DST-like duplicated hour
        df = pd.concat([df.iloc[:k + 1], df.iloc[[k]], df.iloc[k + 1:]])
        df.to_csv(raw_dir / f"Residential_{h}.csv", index=False)
    for st in ["YVR", "WYJ"]:
        w = pd.DataFrame({"date": ts.strftime("%Y-%m-%d"), "hour": ts.hour + 1,
                          "temperature": (8 + 4 * np.sin(2 * np.pi * np.asarray(ts.hour) / 24)).round(1),
                          "humidity": 80, "pressure": 101.2, "weather": "Cloudy"})
        w.to_csv(raw_dir / f"Weather_{st}.csv", index=False)
    pd.DataFrame({"date": ["2016-11-11", "2016-12-25"], "day": ["Friday", "Sunday"],
                  "holiday": ["Remembrance Day", "Christmas Day"]}).to_csv(
        raw_dir / "Holidays.csv", index=False)
    shutil.copy(FIXTURES / "All_Residential.txt", raw_dir / "All_Residential.txt")
    return raw_dir


if __name__ == "__main__":
    import sys
    print(write_sample(Path(sys.argv[1] if len(sys.argv) > 1 else "sample_raw")))
