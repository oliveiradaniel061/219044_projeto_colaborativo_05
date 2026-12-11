#!/usr/bin/env python
"""Step 2 - train and evaluate every model with nested cross-validation.

For each outer fold:
  1. hyper-parameters are searched (RandomizedSearchCV, RMSE) on a random
     subsample of the outer-training rows only, with an inner CV grouped by house;
  2. the best pipeline (preprocessing + model) is refitted on the outer-training
     rows (capped at --max-train-rows) and evaluated once on the outer-test rows;
  3. metrics (overall and per house), best parameters, run time and permutation
     importance are stored.
All models share the same outer folds, scorer and search budget. Two naive
forecasts (value 24 h earlier; mean of the same hour over the last 7 days) are
included as references for forecast skill.

Outputs (results/tables/): fold_metrics.csv, house_metrics.csv,
permutation_importance.csv, run_metadata.json.

Examples:
    python run_models.py                         # all installed models, unseen houses
    python run_models.py --cv temporal           # same houses, later period
    python run_models.py --cv house_temporal     # unseen houses AND later period
    python run_models.py --models naive_lag24h ridge lightgbm --n-iter 30
    python run_models.py --quick                 # smoke test (about a minute)
"""
import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV  # noqa: E402

from hue import config, metrics, models, validation  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=None,
                   help="models to run (default: all installed). Options: naive_lag24h "
                        "naive_same_hour_7d dummy_mean ridge random_forest mlp xgboost "
                        "lightgbm catboost tabpfn")
    p.add_argument("--cv", choices=["house", "temporal", "house_temporal"], default="house",
                   help="outer validation (default: house = test houses never seen in training)")
    p.add_argument("--outer-folds", type=int, default=5,
                   help="house folds (for --cv house and house_temporal)")
    p.add_argument("--n-blocks", type=int, default=5,
                   help="time blocks per house (temporal: n_blocks-1 forward folds)")
    p.add_argument("--inner-folds", type=int, default=3, help="inner folds of the search")
    p.add_argument("--n-iter", type=int, default=20,
                   help="hyper-parameter candidates per model and fold (same for all)")
    p.add_argument("--search-rows", type=int, default=30_000,
                   help="random training rows used for the hyper-parameter search")
    p.add_argument("--max-train-rows", type=int, default=200_000,
                   help="cap on training rows for the final fit of each fold")
    p.add_argument("--tabpfn-max-train", type=int, default=10_000,
                   help="maximum context (training rows) given to TabPFN")
    p.add_argument("--perm-rows", type=int, default=20_000,
                   help="test rows used for permutation importance (0 disables it)")
    p.add_argument("--perm-repeats", type=int, default=3)
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel jobs of the search")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--quick", action="store_true",
                   help="smoke test: 20k rows, 3 outer / 2 inner folds, 2 candidates")
    return p.parse_args()


def peak_memory_mb():
    """Peak resident memory of this process (None where unsupported, e.g. Windows)."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 ** 2 if sys.platform == "darwin" else 1024), 1)


def library_versions():
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    for lib in ["xgboost", "lightgbm", "catboost", "tabpfn", "torch"]:
        try:
            out[lib] = __import__(lib).__version__
        except ImportError:
            pass
    return out


def cap(idx: np.ndarray, n: int, rng) -> np.ndarray:
    return np.sort(rng.choice(idx, n, replace=False)) if len(idx) > n else idx


def main():
    args = parse_args()
    if not config.PROCESSED_FILE.exists():
        sys.exit("data/processed/dataset.csv.gz not found - run `python read_data.py` first")
    meta = json.loads(config.PROCESSED_META.read_text())
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["timestamp"])
    numeric, nominal = meta["numeric_features"], meta["nominal_features"]
    horizon = meta["horizon_h"]

    if args.quick:
        df = df.sample(n=min(20_000, len(df)), random_state=args.seed).reset_index(drop=True)
        args.outer_folds, args.inner_folds, args.n_iter = 3, 2, 2
        args.search_rows, args.max_train_rows, args.perm_rows = 5_000, 20_000, 2_000

    X, y, houses = df[numeric + nominal], df[config.TARGET].to_numpy(), df["house"].to_numpy()
    splits = validation.outer_splits(df, args.cv, args.outer_folds, args.n_blocks, args.seed)

    available = models.registry(args.seed, horizon=horizon, quick=args.quick,
                                tabpfn_max_train=args.tabpfn_max_train)
    names = args.models or list(available)
    missing = [n for n in names if n not in available]
    if missing:
        sys.exit(f"Not available (unknown or library not installed): {missing}")

    print(f"{len(df)} rows, {df['house'].nunique()} houses | horizon={horizon} h | "
          f"weather={meta['weather_mode']} | cv={args.cv} ({len(splits)} folds) | models={names}")
    rng = np.random.default_rng(args.seed)
    rows, house_rows, importances = [], [], []
    for name in names:
        estimator, space = available[name]
        for fold, (tr, te) in enumerate(splits):
            fit_idx = cap(tr, args.max_train_rows, rng)
            t0 = time.perf_counter()
            pipe = models.make_pipeline_for(estimator, numeric, nominal)
            best_params, best_inner = {}, np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                if space:
                    s_idx = cap(tr, args.search_rows, rng)
                    search = RandomizedSearchCV(
                        pipe, space, n_iter=args.n_iter, scoring=metrics.SEARCH_SCORING,
                        cv=validation.inner_cv(args.inner_folds, args.seed),
                        n_jobs=args.n_jobs, random_state=args.seed, refit=False)
                    search.fit(X.iloc[s_idx], y[s_idx], groups=houses[s_idx])
                    best_params, best_inner = search.best_params_, -search.best_score_
                    pipe.set_params(**best_params)
                fitted = pipe.fit(X.iloc[fit_idx], y[fit_idx])
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            pred = fitted.predict(X.iloc[te])
            predict_time = time.perf_counter() - t1
            scores = metrics.compute(y[te], pred)

            rows.append({
                "model": name, "fold": fold, "n_train": len(tr), "n_train_fit": len(fit_idx),
                "n_test": len(te), "test_houses": int(np.unique(houses[te]).size),
                **scores, "inner_cv_rmse": best_inner,
                "fit_time_s": round(fit_time, 2), "predict_time_s": round(predict_time, 3),
                "n_candidates": args.n_iter if space else 0,
                "best_params": json.dumps({k.replace("model__", ""): v
                                           for k, v in best_params.items()}, default=str),
            })
            res = pd.DataFrame({"house": houses[te], "y": y[te], "p": pred})
            for h, g in res.groupby("house"):
                house_rows.append({"model": name, "fold": fold, "house": h, "n": len(g),
                                   **metrics.compute(g["y"], g["p"])})
            print(f"  {name:20s} fold {fold}: rmse={scores['rmse']:.4f} mae={scores['mae']:.4f} "
                  f"r2={scores['r2']:.3f} ({fit_time:.1f}s)")

            if args.perm_rows and not models.is_naive(estimator) and name != "dummy_mean":
                p_idx = cap(te, args.perm_rows, rng)
                pi = permutation_importance(fitted, X.iloc[p_idx], y[p_idx],
                                            scoring=metrics.SEARCH_SCORING,
                                            n_repeats=args.perm_repeats,
                                            random_state=args.seed, n_jobs=1)
                importances += [{"model": name, "fold": fold, "feature": f,
                                 "importance_mean": m, "importance_std": s}
                                for f, m, s in zip(numeric + nominal,
                                                   pi.importances_mean, pi.importances_std)]
        # save after every model so a long run can be inspected
        config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(config.RESULTS_TABLES / "fold_metrics.csv", index=False)
        pd.DataFrame(house_rows).to_csv(config.RESULTS_TABLES / "house_metrics.csv", index=False)
        if importances:
            pd.DataFrame(importances).to_csv(
                config.RESULTS_TABLES / "permutation_importance.csv", index=False)

    run_meta = {
        "args": vars(args), "search_scoring": metrics.SEARCH_SCORING, "horizon_h": horizon,
        "weather_mode": meta["weather_mode"], "n_rows": len(df), "n_folds": len(splits),
        "fold_sizes": [[len(tr), len(te)] for tr, te in splits],
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "cpu_count": os.cpu_count(), "peak_rss_mb": peak_memory_mb()},
        "versions": library_versions(),
    }
    (config.RESULTS_TABLES / "run_metadata.json").write_text(
        json.dumps(run_meta, indent=2, default=str))
    print("Wrote results/tables/fold_metrics.csv, house_metrics.csv, "
          "permutation_importance.csv, run_metadata.json")


if __name__ == "__main__":
    main()
