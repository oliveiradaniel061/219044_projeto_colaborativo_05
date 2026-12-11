import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from sample_data import FIXTURES, write_sample  # noqa: E402


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return write_sample(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="session")
def metadata():
    from hue import data
    return data.load_metadata(FIXTURES / "All_Residential.txt")


@pytest.fixture(scope="session")
def dataset(raw_dir, metadata):
    import pandas as pd
    from hue import data
    meta = metadata.set_index("house")
    weather = data.load_weather(raw_dir / "Weather_YVR.csv")
    holidays = data.load_holidays(raw_dir / "Holidays.csv")
    frames = []
    for h, p in data.house_files(raw_dir).items():
        energy, _ = data.load_energy(p)
        frames.append(data.house_features(h, energy, weather, holidays, meta.loc[h]))
    return pd.concat(frames, ignore_index=True)
