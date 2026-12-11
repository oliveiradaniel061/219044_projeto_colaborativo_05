import numpy as np
import pandas as pd

from hue import config, data


def test_metadata_parses_real_summary_table(metadata):
    assert len(metadata) == 28
    assert metadata["house"].tolist() == list(range(1, 29))
    h1 = metadata.set_index("house").loc[1]
    assert h1["house_type"] == "bungalow" and h1["region"] == "YVR"
    assert h1["hvac"] == "FAGF + FPG + HP" and h1["has_heat_pump"] == 1.0
    assert metadata.set_index("house").loc[18, "ev_kwh"] == 85
    assert metadata.set_index("house").loc[15, "region"] == "WYJ"
    assert np.isnan(metadata.set_index("house").loc[7, "heat_gas"])   # house 7 has no details


def test_hvac_flags():
    f = data.hvac_flags("BHE, NAC")
    assert f == {"heat_electric": 1.0, "heat_gas": 0.0, "has_ac": 0.0, "has_heat_pump": 0.0}
    assert data.hvac_flags("FAGF, PAC")["has_ac"] == 1.0


def test_hours_1_to_24_and_0_to_23_give_the_same_timestamps(tmp_path):
    from sample_data import write_sample
    a = write_sample(tmp_path / "a", houses=(3,), days=3)
    b = write_sample(tmp_path / "b", houses=(3,), days=3, energy_hours_1_24=True)
    ea, _ = data.load_energy(a / "Residential_3.csv")
    eb, _ = data.load_energy(b / "Residential_3.csv")
    pd.testing.assert_series_equal(ea, eb)
    assert ea.index[0] == pd.Timestamp("2016-10-20 00:00")


def test_dst_duplicates_are_collapsed_and_gaps_kept(raw_dir):
    energy, info = data.load_energy(raw_dir / "Residential_1.csv")
    assert info["dst_duplicates"] == 1
    assert energy.index.is_unique and energy.index.freq == "h"
    assert energy.isna().sum() == 3


def test_weather_hour_24_maps_to_23h(raw_dir):
    w = data.load_weather(raw_dir / "Weather_YVR.csv")
    assert w.index[0] == pd.Timestamp("2016-10-20 00:00")
    assert w.index[-1].hour == 23


def test_lags_never_shorter_than_horizon(raw_dir):
    energy, _ = data.load_energy(raw_dir / "Residential_3.csv")
    for horizon in (1, 24):
        df = data.house_features(3, energy, None, set(), None, horizon=horizon,
                                 weather_mode="none").set_index("timestamp")
        t = df.index[100]
        assert df.loc[t, f"lag_{horizon}h"] == energy.get(t - pd.Timedelta(hours=horizon))
        window = energy[t - pd.Timedelta(hours=horizon + 23): t - pd.Timedelta(hours=horizon)]
        assert np.isclose(df.loc[t, "mean_24h_at_origin"], window.mean())


def test_lagged_weather_is_shifted_by_horizon(raw_dir):
    energy, _ = data.load_energy(raw_dir / "Residential_3.csv")
    w = data.load_weather(raw_dir / "Weather_YVR.csv")
    obs = data.house_features(3, energy, w, set(), None, weather_mode="observed").set_index("timestamp")
    lag = data.house_features(3, energy, w, set(), None, weather_mode="lagged").set_index("timestamp")
    t = lag.index[50]
    assert lag.loc[t, "temperature"] == w.loc[t - pd.Timedelta(hours=24), "temperature"]
    assert obs.loc[t, "temperature"] == w.loc[t, "temperature"]


def test_holidays_and_features(dataset):
    assert dataset.loc[dataset["timestamp"].dt.strftime("%Y-%m-%d") == "2016-11-11",
                       "is_holiday"].eq(1).all()
    numeric, nominal = data.feature_columns("observed")
    assert set(numeric + nominal) <= set(dataset.columns)
    assert not set(numeric + nominal) & set(config.FORBIDDEN_FEATURES)
    assert dataset[config.TARGET].notna().all()
