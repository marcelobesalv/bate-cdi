"""Step 5: one table with every model, from the scores saved by the training steps.

    python -m batecdi.report            # validation set
    python -m batecdi.report --final    # test set: only for the last run of the project

Writes reports/results_<split>.md and reports/equity_<split>.png.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config, dataset
from .evaluate import performance, ranking_metrics, simulate


def scores_path(split: str):
    return config.REPORTS_DIR / f"scores_{split}.parquet"


def save_scores(split: str, samples: pd.DataFrame, scores: dict[str, np.ndarray]) -> None:
    """Adds (or replaces) one column per model in reports/scores_<split>.parquet."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = scores_path(split)
    table = pd.read_parquet(path) if path.exists() else samples[["date", "ticker"]].copy()
    for name, values in scores.items():
        table[name] = np.asarray(values, dtype=float)
    table.to_parquet(path, index=False)


def build(split: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    samples, _, _ = dataset.load(split)
    scores = pd.read_parquet(scores_path(split))
    assert (scores["ticker"].to_numpy() == samples["ticker"].to_numpy()).all(), "rebuild the scores"
    wide = dataset.load_wide()
    models = [c for c in scores.columns if c not in ("date", "ticker")]
    ranking, strategy, curves = [], [], {}
    for name in models:
        s = scores[name].to_numpy()
        ranking.append({"model": name, **ranking_metrics(samples, s)})
        for trend in (False, True):
            sim = simulate(samples, s, wide, trend_filter=trend)
            label = f"{name} + trend filter" if trend else name
            strategy.append({"strategy": label, **performance(sim["strategy"], sim["cdi"]),
                             "turnover": sim["turnover"].mean()})
            curves[label] = sim
    sim = next(iter(curves.values()))
    for bench in ("cdi", "universe", "market"):
        strategy.append({"strategy": {"cdi": "CDI", "universe": "all 100 stocks, equal weight",
                                      "market": config.MARKET}[bench],
                         **performance(sim[bench], sim["cdi"]), "turnover": np.nan})
    return pd.DataFrame(ranking).set_index("model"), pd.DataFrame(strategy).set_index("strategy"), curves


def plot(curves: dict[str, pd.DataFrame], names: list[str], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in names:
        ax.plot((1 + curves[name]["strategy"]).cumprod(), label=name, linewidth=1.8)
    base = next(iter(curves.values()))
    ax.plot((1 + base["cdi"]).cumprod(), label="CDI", color="black", linestyle="--", linewidth=1.2)
    ax.plot((1 + base["market"]).cumprod(), label=config.MARKET, color="gray", linestyle=":", linewidth=1.2)
    ax.set_ylabel("Growth of R$ 1 (after costs)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="report the locked test set")
    split = "test" if ap.parse_args().final else "val"
    ranking, strategy, curves = build(split)

    fmt_rank = ranking.assign(precision=ranking["precision"] * 100, excess=ranking["excess"] * 100)
    fmt_rank = fmt_rank.round({"auc": 3, "ic": 3, "ic_t": 2, "precision": 1, "excess": 2})
    fmt_rank.columns = ["AUC", "IC", "IC t-stat", f"Precision@{config.TOP_K} (%)",
                        f"Top-{config.TOP_K} excess return (% / month)"]
    pct = strategy[["return", "vol", "max_drawdown", "beats_cdi"]] * 100
    fmt_strat = pd.concat([pct.round(1), strategy[["sharpe", "turnover"]].round(2)], axis=1)
    fmt_strat.columns = ["Return (% / yr)", "Volatility (% / yr)", "Max drawdown (%)",
                         "Periods beating CDI (%)", "Sharpe vs CDI", "Turnover / rebalance"]

    samples, _, _ = dataset.load(split)
    n_periods = len(next(iter(curves.values())))
    text = (f"# Results on the {'TEST' if split == 'test' else 'validation'} set\n\n"
            f"{samples['date'].min().date()} to {samples['date'].max().date()}, "
            f"{samples['date'].nunique()} weekly dates, {len(samples):,} samples.\n\n"
            f"## Ranking quality\n\n{fmt_rank.to_markdown()}\n\n"
            f"## Strategy simulation (top {config.TOP_K}, {n_periods} holding periods of "
            f"{config.STEP * config.REBALANCE_EVERY} trading days, "
            f"{config.COST_PER_SIDE * 1e4:.0f} bps per side)\n\n{fmt_strat.to_markdown()}\n")
    (config.REPORTS_DIR / f"results_{split}.md").write_text(text, encoding="utf-8")
    best = ranking["auc"].idxmax()
    plot(curves, [best, f"{best} + trend filter"], config.REPORTS_DIR / f"equity_{split}.png")
    print(text)


if __name__ == "__main__":
    main()
