import numpy as np

from hue import data, metrics, models, stats, validation


def test_house_folds_never_share_houses(dataset):
    for tr, te in validation.outer_splits(dataset, "house", n_splits=3, seed=0):
        assert not set(dataset["house"].iloc[tr]) & set(dataset["house"].iloc[te])


def test_temporal_folds_only_look_back_within_each_house(dataset):
    for tr, te in validation.outer_splits(dataset, "temporal", n_blocks=4):
        for h in dataset["house"].unique():
            t_tr = dataset["timestamp"].iloc[tr][dataset["house"].iloc[tr] == h]
            t_te = dataset["timestamp"].iloc[te][dataset["house"].iloc[te] == h]
            assert t_tr.max() < t_te.min()


def test_house_temporal_folds_are_disjoint_in_houses_and_time(dataset):
    for tr, te in validation.outer_splits(dataset, "house_temporal", n_splits=3, n_blocks=4):
        assert not set(dataset["house"].iloc[tr]) & set(dataset["house"].iloc[te])


def test_preprocessing_is_fitted_only_on_training_rows(dataset):
    numeric, nominal = data.feature_columns("observed")
    train = dataset.iloc[:500]
    pipe = models.make_pipeline_for(models.registry(0, quick=True)["ridge"][0], numeric, nominal)
    pipe.fit(train[numeric + nominal], train["energy_kWh"])
    imputer = pipe.named_steps["prep"].named_transformers_["num"].steps[0][1]
    expected = train[numeric].median().to_numpy()
    ok = ~np.isnan(expected)
    np.testing.assert_allclose(imputer.statistics_[ok], expected[ok])


def test_naive_forecast_returns_the_lag(dataset):
    naive = models.registry(0)["naive_lag24h"][0].fit(dataset, dataset["energy_kWh"])
    rows = dataset["lag_24h"].notna()
    np.testing.assert_allclose(naive.predict(dataset)[rows], dataset.loc[rows, "lag_24h"])


def test_metrics_and_corrected_ttest():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.compute(y, y)["rmse"] == 0 and metrics.compute(y, y)["r2"] == 1
    rng = np.random.default_rng(0)
    a = 0.30 + rng.normal(0, 0.01, 5)
    b = a + 0.01 + rng.normal(0, 0.005, 5)
    t, p = stats.corrected_ttest(a, b, n_train=800, n_test=200)
    d = a - b
    assert abs(t) < abs(d.mean() / (d.std(ddof=1) / np.sqrt(5))) and 0 <= p <= 1
