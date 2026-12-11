#!/usr/bin/env python
"""Step 3 - summarise and compare the results of run_models.py.

Reads results/tables/fold_metrics.csv (and house_metrics.csv,
permutation_importance.csv when present) and writes:
  results/tables/summary_metrics.csv / .md  mean, std across folds, corrected 95% CI
                                            and forecast skill vs. a naive reference
  results/tables/stat_tests.csv             each model vs. the best one: corrected
                                            resampled t-test (Nadeau & Bengio, 2003)
                                            with Holm adjustment
  results/tables/computational_cost.csv     fit/predict time and candidates per model
  results/tables/house_summary.csv          error of the best model per house
  results/tables/importance_summary.csv     permutation importance averaged over folds
  results/figures/metric_by_model.png       fold scores and mean +/- 95% CI
  results/figures/permutation_importance.png
  results/figures/cost_vs_performance.png

Forecast skill = 1 - RMSE(model) / RMSE(reference), computed fold by fold.
Permutation importance measures predictive importance only - not causal effects.

Examples:
    python analyze_results.py
    python analyze_results.py --metric mae --reference naive_same_hour_7d
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hue import config, stats  # noqa: E402
from hue.metrics import LOWER_IS_BETTER, METRICS  # noqa: E402

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metric", choices=METRICS, default="rmse",
                   help="metric used to rank models and run the tests (default: rmse)")
    p.add_argument("--reference", default=None,
                   help="naive model used for forecast skill (default: naive_lag<horizon>h)")
    p.add_argument("--alpha", type=float, default=0.05, help="significance level")
    p.add_argument("--top-features", type=int, default=12)
    return p.parse_args()


def style(ax, grid_axis="x"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def add_skill(folds: pd.DataFrame, reference: str) -> pd.DataFrame:
    ref = folds[folds["model"] == reference].set_index("fold")["rmse"]
    folds = folds.copy()
    folds["skill"] = 1 - folds["rmse"] / folds["fold"].map(ref)
    return folds


def summarise(folds: pd.DataFrame, cols: list[str], alpha: float) -> pd.DataFrame:
    out = []
    for model, g in folds.groupby("model"):
        n_tr, n_te = g["n_train"].mean(), g["n_test"].mean()
        row = {"model": model, "n_folds": len(g)}
        for m in cols:
            lo, hi = stats.corrected_ci(g[m], n_tr, n_te, alpha)
            row |= {f"{m}_mean": g[m].mean(), f"{m}_std": g[m].std(ddof=1),
                    f"{m}_ci_low": lo, f"{m}_ci_high": hi}
        out.append(row)
    return pd.DataFrame(out)


def tests_vs_best(folds: pd.DataFrame, metric: str, best: str) -> pd.DataFrame:
    wide = folds.pivot(index="fold", columns="model", values=metric)
    n_tr, n_te = folds["n_train"].mean(), folds["n_test"].mean()
    rows = []
    for model in wide.columns.drop(best):
        t, p = stats.corrected_ttest(wide[best], wide[model], n_tr, n_te)
        rows.append({"best": best, "model": model,
                     "mean_diff": (wide[best] - wide[model]).mean(), "t": t, "p_value": p})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = stats.holm(res["p_value"])
    return res


def markdown_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    args = parse_args()
    path = config.RESULTS_TABLES / "fold_metrics.csv"
    if not path.exists():
        sys.exit("results/tables/fold_metrics.csv not found - run `python run_models.py` first")
    folds = pd.read_csv(path)
    config.RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    m = args.metric
    naive = sorted(n for n in folds["model"].unique() if n.startswith("naive_lag"))
    reference = args.reference or (naive[0] if naive else None)
    cols = list(METRICS)
    if reference in set(folds["model"]):
        folds = add_skill(folds, reference)
        cols.append("skill")

    summary = summarise(folds, cols, args.alpha)
    summary = summary.sort_values(f"{m}_mean", ascending=LOWER_IS_BETTER[m])
    summary.to_csv(config.RESULTS_TABLES / "summary_metrics.csv", index=False)
    best = summary.iloc[0]["model"]

    pretty = pd.DataFrame({"model": summary["model"]})
    for k in cols:
        pretty[k] = [f"{a:.4f} ± {s:.4f}" for a, s in
                     zip(summary[f"{k}_mean"], summary[f"{k}_std"])]
    note = f"; skill vs. {reference}" if "skill" in cols else ""
    (config.RESULTS_TABLES / "summary_metrics.md").write_text(
        f"Mean ± std across {int(summary['n_folds'].max())} outer folds "
        f"(sorted by {m}{note}).\n\n" + markdown_table(pretty) + "\n")

    tests = tests_vs_best(folds, m, best)
    tests.to_csv(config.RESULTS_TABLES / "stat_tests.csv", index=False)

    cost = folds.groupby("model").agg(
        fit_time_total_s=("fit_time_s", "sum"), fit_time_mean_s=("fit_time_s", "mean"),
        predict_time_mean_s=("predict_time_s", "mean"),
        candidates_per_fold=("n_candidates", "first")).reset_index()
    cost.to_csv(config.RESULTS_TABLES / "computational_cost.csv", index=False)

    house_path = config.RESULTS_TABLES / "house_metrics.csv"
    if house_path.exists():
        hm = pd.read_csv(house_path)
        keep = [best] + ([reference] if reference and reference != best else [])
        (hm[hm["model"].isin(keep)]
         .groupby(["house", "model"])[["rmse", "mae", "nrmse"]].mean()
         .unstack("model").round(4)
         .to_csv(config.RESULTS_TABLES / "house_summary.csv"))

    # Figure 1 - fold scores and corrected 95% CI per model (best on top)
    order = summary["model"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(order) + 1.2))
    s = summary.set_index("model")
    for i, model in enumerate(order):
        g = folds[folds["model"] == model][m]
        ax.plot([s.loc[model, f"{m}_ci_low"], s.loc[model, f"{m}_ci_high"]], [i, i],
                color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(g, np.full(len(g), i), s=22, color=INK2, alpha=0.55, zorder=3, linewidths=0)
        ax.scatter(s.loc[model, f"{m}_mean"], i, s=64, color=BLUE, zorder=4,
                   edgecolors="white", linewidths=2)
    ax.set_yticks(range(len(order)), order)
    better = "lower" if LOWER_IS_BETTER[m] else "higher"
    ax.set_xlabel(f"{m} on outer folds ({better} is better; dot = mean, bar = corrected 95% CI)",
                  color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(config.RESULTS_FIGURES / "metric_by_model.png", dpi=200)
    plt.close(fig)

    # Figure 2 - permutation importance of the best learned model
    imp_path = config.RESULTS_TABLES / "permutation_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path)
        agg = (imp.groupby(["model", "feature"])["importance_mean"].agg(["mean", "std"])
               .reset_index().sort_values(["model", "mean"], ascending=[True, False]))
        agg.to_csv(config.RESULTS_TABLES / "importance_summary.csv", index=False)
        learned = [x for x in summary["model"] if x in set(imp["model"])]
        if learned:
            top = agg[agg["model"] == learned[0]].head(args.top_features).iloc[::-1]
            fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(top) + 1.2))
            ax.barh(top["feature"], top["mean"], xerr=top["std"].fillna(0), color=BLUE,
                    height=0.6, error_kw={"ecolor": INK2, "lw": 1})
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_xlabel("increase in RMSE (kWh) when the feature is permuted "
                          "(mean ± std over folds)", color=INK)
            ax.set_title(f"Permutation importance - {learned[0]}", color=INK, loc="left")
            style(ax)
            fig.tight_layout()
            fig.savefig(config.RESULTS_FIGURES / "permutation_importance.png", dpi=200)
            plt.close(fig)

    # Figure 3 - cost vs. performance
    cp = cost.merge(summary[["model", f"{m}_mean"]], on="model")
    cp["fit_time_total_s"] = cp["fit_time_total_s"].clip(lower=0.01)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(cp["fit_time_total_s"], cp[f"{m}_mean"], s=48, color=BLUE, zorder=3)
    for _, r in cp.iterrows():
        ax.annotate(r["model"], (r["fit_time_total_s"], r[f"{m}_mean"]),
                    xytext=(6, 4), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("total search + fit time over all folds (s, log scale)", color=INK)
    ax.set_ylabel(f"mean {m}", color=INK)
    style(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(config.RESULTS_FIGURES / "cost_vs_performance.png", dpi=200)
    plt.close(fig)

    print((config.RESULTS_TABLES / "summary_metrics.md").read_text())
    print(f"Best by {m}: {best}")
    if len(tests):
        print(tests.round(4).to_string(index=False))
    print(cost.round(2).to_string(index=False))
    print("Wrote tables to results/tables/ and figures to results/figures/")


if __name__ == "__main__":
    main()
