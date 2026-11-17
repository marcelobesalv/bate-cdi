"""The figures of the README, from the data and the results already on disk.

    python -m batecdi.figures

Needs data/processed/ (python -m batecdi.data.build and batecdi.dataset), the step 1
results (python -m batecdi.article) and the validation scores (baselines, deep).
Writes PNG files to reports/figures/. Reads train and validation data only.
"""
from __future__ import annotations

import json
import re

import matplotlib
import matplotlib.dates
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, dataset  # noqa: E402
from .evaluate import simulate  # noqa: E402

OUT = config.REPORTS_DIR / "figures"

# reference palette (light mode): categorical slots in fixed order, ink and chart chrome
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#fcfcfb", "#f0efec"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titlesize": 11.5, "axes.titlecolor": INK, "axes.labelsize": 9.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
    "lines.linewidth": 2, "font.size": 9.5,
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print(f"reports/figures/{name}")


def md_table(path, first_column: str) -> pd.DataFrame:
    """The first markdown table of a report whose header starts with `first_column`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if re.match(rf"\|\s*{first_column}\s*\|", line))
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    table = pd.DataFrame(rows[2:], columns=rows[0]).set_index(rows[0][0])
    def number(column):
        try:
            return pd.to_numeric(column)
        except (ValueError, TypeError):
            return column
    return table.apply(number)


# ---------------------------------------------------------------------------------- step 2
def article_rmse():
    res = json.loads((config.REPORTS_DIR / "step1_article" / "results.json").read_text())["replica"]
    names = ["LSTM (article)", "GRU (article)", "Tomorrow = today\n(no model)"]
    values = [np.mean(res["lstm"]["rmse_test"]), np.mean(res["gru"]["rmse_test"]),
              res["persistence"]["rmse_test"]]
    colors = [BLUE, BLUE, ORANGE]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], height=0.55)
    for bar, v in zip(bars, values[::-1]):
        ax.text(v + 0.015, bar.get_y() + bar.get_height() / 2, f"R$ {v:.2f}", va="center", color=INK)
    ax.set_xlabel("Average error of the forecast on the test period (RMSE, R$) - lower is better")
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_title("Copying yesterday's price beats both networks")
    _grid(ax, "x")
    _save(fig, "step2_rmse.png")


# ---------------------------------------------------------------------------------- step 3
def split_adjustment():
    panel = pd.read_parquet(config.PROCESSED_DIR / "panel.parquet", columns=["ticker", "date", "close", "adj_close"])
    s = panel[(panel["ticker"] == "MGLU3") & panel["date"].between("2019-03-01", "2021-03-31")].set_index("date")
    # the adjusted series is in today's share units (a 10-to-1 reverse split came in 2024),
    # so rescale it to meet the raw price at the end of the window
    adjusted = s["adj_close"] * s["close"].iloc[-1] / s["adj_close"].iloc[-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.plot(s.index, s["close"], color=MUTED, linewidth=1.6, label="Raw price in B3's file")
    ax.plot(s.index, adjusted, color=BLUE, label="Adjusted price (used by the project)")
    for date, text in (("2019-08-06", "8-for-1 split:\nfake -88% day"), ("2020-10-14", "4-for-1 split:\nfake -75% day")):
        d = pd.Timestamp(date)
        y = s["close"].loc[:d].iloc[-2]
        ax.annotate(text, xy=(d, y), xytext=(d + pd.Timedelta(days=25), y * 0.97),
                    color=INK_2, fontsize=8.5, va="top",
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_ylabel("MGLU3 price, R$ (log scale)")
    ax.legend(loc="lower right")
    ax.set_title("Splits look like crashes in the raw data")
    _grid(ax)
    _save(fig, "step3_split_adjustment.png")


# ---------------------------------------------------------------------------------- step 4/8
def label_vs_volatility():
    """Real data: share of stocks with each label, by volatility quintile (train years)."""
    samples, x, _ = dataset.load("train")
    vol = x[:, dataset.FEATURES.index("vol_63")]           # ranked per date, -0.5..0.5
    quintile = np.minimum(((vol + 0.5) * 5).astype(int), 4) + 1
    pct = samples.groupby("date")["fwd_ret"].rank(pct=True).to_numpy()
    df = pd.DataFrame({"q": quintile, "top": pct > 2 / 3, "bottom": pct <= 1 / 3, "median": pct > 0.5})
    share = df.groupby("q")[["top", "bottom", "median"]].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    ax = axes[0]
    ax.plot(share.index, share["top"], color=ORANGE, marker="o", markersize=7, label="Ends in the top third")
    ax.plot(share.index, share["bottom"], color=BLUE, marker="o", markersize=7, label="Ends in the bottom third")
    ax.axhline(100 / 3, color=MUTED, linewidth=1, linestyle="--")
    ax.text(1, 100 / 3 + 2, "1 in 3 if volatility didn't matter", color=MUTED, fontsize=8.5)
    ax.set_title("Old label: \"top third\"")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.plot(share.index, share["median"], color=AQUA, marker="o", markersize=7, label="Beats the median")
    ax.axhline(50, color=MUTED, linewidth=1, linestyle="--")
    ax.text(1.9, 54, "1 in 2 if volatility didn't matter", color=MUTED, fontsize=8.5)
    ax.text(5, share["median"].iloc[-1] - 3, "Beats the median", color=INK, ha="right", fontsize=9)
    ax.set_title("New label: \"beats the median\"")
    for ax in axes:
        ax.set_xticks(range(1, 6), ["1\ncalmest", "2", "3", "4", "5\nmost volatile"])
        ax.set_xlabel("Volatility quintile on the sample date")
        _grid(ax)
    axes[0].set_ylabel("Share of stock-months, 2011-2021 (%)")
    axes[0].set_ylim(20, 60)
    fig.suptitle("Volatile stocks land in both tails more often, so \"top third\" rewards volatility",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    _save(fig, "step8_label_vs_volatility.png")


# ---------------------------------------------------------------------------------- step 5
def split_timeline():
    samples = pd.read_parquet(config.PROCESSED_DIR / "samples.parquet", columns=["date", "split"])
    counts = samples.groupby([samples["date"].dt.year, "split"]).size().unstack(fill_value=0)
    colors = {"train": BLUE, "val": ORANGE, "test": AQUA, "purged": MUTED}
    labels = {"train": "Train", "val": "Validation", "test": "Test (locked)", "purged": "Purged border"}
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bottom = np.zeros(len(counts))
    for split in ("train", "val", "test", "purged"):
        if split in counts:
            ax.bar(counts.index, counts[split], bottom=bottom, color=colors[split], width=0.8,
                   label=labels[split], edgecolor=SURFACE, linewidth=1)
            bottom += counts[split].to_numpy()
    for split, year in (("train", 2016), ("val", 2022.5), ("test", 2025)):
        ax.text(year, bottom.max() * 1.04, labels[split], ha="center", color=INK, fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_ylabel("Samples (stock, week)")
    ax.set_xticks(counts.index, [str(y) if y % 2 else "" for y in counts.index])
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, -0.12))
    ax.set_title("Split by time: the model never sees a later year than the one it is judged on")
    _grid(ax)
    _save(fig, "step5_splits.png")


# ---------------------------------------------------------------------------------- step 8
def signals_by_year():
    table = md_table(config.REPORTS_DIR / "signal_ic_by_year.md", "Year")
    years = [y for y in table.index if str(y).isdigit()]
    t = table.loc[years].astype(float)
    t.index = t.index.astype(int)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.axvspan(2015.5, 2019.5, color=NEUTRAL, zorder=0)
    ax.text(2017.5, 0.205, "2016-2019:\nvolatile stocks won", ha="center", va="top", color=INK_2, fontsize=8.5)
    ax.axvspan(2021.5, 2023.5, color="#fdf0ea", zorder=0)
    ax.text(2022.5, 0.205, "Validation", ha="center", va="top", color=INK_2, fontsize=8.5)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.plot(t.index, t["Momentum 12-1"], color=BLUE, marker="o", markersize=6, label="Momentum 12-1")
    ax.plot(t.index, t["Volatility (63 days)"], color=ORANGE, marker="o", markersize=6, label="Volatility")
    ax.text(2013, t.loc[2013, "Momentum 12-1"] + 0.022, "Momentum 12-1", color=INK, fontsize=9, ha="center")
    ax.text(2013, t.loc[2013, "Volatility (63 days)"] - 0.035, "Volatility", color=INK, fontsize=9, ha="center")
    ax.set_ylabel("Rank correlation with next month's return")
    ax.set_xticks(t.index, [str(y) for y in t.index])
    ax.set_ylim(-0.22, 0.22)
    ax.legend(loc="lower left")
    ax.set_title("On B3, past winners keep winning and calm stocks beat volatile ones, except in 2016-2019")
    _grid(ax)
    _save(fig, "step8_signals_by_year.png")


def label_ablation():
    old = md_table(config.REPORTS_DIR / "ablation_top_third" / "results_val.md", "model")
    new = md_table(config.REPORTS_DIR / "results_val.md", "model")
    models = ["logistic", "boosting", "mlp", "lstm", "cnn", "hybrid"]
    names = ["Logistic regression", "Gradient boosting", "MLP", "LSTM", "1D CNN", "LSTM + features"]
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.barh(y + 0.19, old.loc[models, "IC"], height=0.36, color=ORANGE, label="Old label: top third")
    ax.barh(y - 0.19, new.loc[models, "IC"], height=0.36, color=BLUE, label="New label: beats the median")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, names)
    ax.set_xlabel("Rank correlation between score and next month's return, validation 2022-2023")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    ax.set_title("Same models, same data: changing the label turns every model from wrong to right")
    _grid(ax, "x")
    _save(fig, "step8_label_ablation.png")


# ---------------------------------------------------------------------------------- step 9
def auc_by_model():
    table = md_table(config.REPORTS_DIR / "results_val.md", "model")
    seeds = json.loads((config.REPORTS_DIR / "deep_seeds_val.json").read_text())
    order = [("low_vol", "Low volatility", "1 signal"), ("momentum_12_1", "Momentum 12-1", "1 signal"),
             ("reversal_1m", "Last-month reversal", "1 signal"),
             ("logistic", "Logistic regression", "16 features"), ("boosting", "Gradient boosting", "16 features"),
             ("mlp", "MLP", "16 features"), ("lstm", "LSTM", "60-day sequences"),
             ("cnn", "1D CNN", "60-day sequences"), ("hybrid", "LSTM + features", "60-day sequences")]
    colors = {"1 signal": AQUA, "16 features": ORANGE, "60-day sequences": BLUE}
    fig, ax = plt.subplots(figsize=(10, 4.3))
    y = np.arange(len(order))[::-1]
    for yi, (key, name, kind) in zip(y, order):
        auc = table.loc[key, "AUC"]
        ax.plot([0.5, auc], [yi, yi], color=GRID, linewidth=2, zorder=1)
        if key in seeds:
            ax.scatter(seeds[key]["val_auc_per_seed"], [yi] * len(seeds[key]["val_auc_per_seed"]),
                       s=22, color=colors[kind], alpha=0.35, zorder=2, linewidths=0)
        ax.scatter([auc], [yi], s=80, color=colors[kind], zorder=3, edgecolors=SURFACE, linewidths=1.5)
        right = max([auc] + seeds.get(key, {}).get("val_auc_per_seed", []))
        ax.text(right + 0.0018, yi, f"{auc:.3f}", va="center", color=INK, fontsize=9)
    ax.axvline(0.5, color=INK_2, linewidth=1, linestyle="--")
    ax.text(0.5, len(order) - 0.35, "coin flip", color=INK_2, fontsize=8.5, ha="center")
    ax.set_yticks(y, [name for _, name, _ in order])
    for tick, (_, _, kind) in zip(ax.get_yticklabels(), order[::-1][::-1]):
        tick.set_color(INK)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=k) for k, c in colors.items()]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color=MUTED, alpha=0.5, markersize=5,
                              label="one seed (networks)"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), title="Inputs",
              title_fontsize=9, alignment="left")
    ax.set_xlim(0.47, 0.57)
    ax.set_ylim(-0.7, len(order) - 0.1)
    ax.set_xlabel("AUC on validation 2022-2023 (chance that a winner is ranked above a loser)")
    ax.set_title("Sequence models are the best fitted models, but the plain low-volatility signal does as well")
    _grid(ax, "x")
    _save(fig, "step9_auc.png")


def equity_curves():
    samples, _, _ = dataset.load("val")
    scores = pd.read_parquet(config.REPORTS_DIR / "scores_val.parquet")
    wide = dataset.load_wide()
    lstm = simulate(samples, scores["lstm"].to_numpy(), wide, trend_filter=False)
    low_vol = simulate(samples, scores["low_vol"].to_numpy(), wide, trend_filter=False)
    series = [("LSTM, top 10", lstm["strategy"], BLUE, "-"),
              ("Low volatility, top 10", low_vol["strategy"], ORANGE, "-"),
              (f"{config.MARKET} (Ibovespa)", lstm["market"], AQUA, "-"),
              ("All 100 stocks, equal weight", lstm["universe"], YELLOW, "-"),
              ("CDI", lstm["cdi"], INK, "--")]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ends = []
    for name, returns, color, style in series:
        wealth = pd.concat([pd.Series([1.0], index=[returns.index[0] - pd.Timedelta(days=1)]),
                            (1 + returns).cumprod()])
        ax.plot(wealth.index, wealth, color=color, linestyle=style, label=name,
                linewidth=1.6 if style == "--" else 2)
        ends.append((wealth.iloc[-1], name))
    last = lstm.index[-1] + pd.Timedelta(days=12)
    placed = []
    for value, name in sorted(ends):
        y = value
        while any(abs(y - p) < 0.035 for p in placed):
            y += 0.035
        placed.append(y)
        ax.text(last, y, f"{name}: {value - 1:+.0%}", va="center", color=INK, fontsize=8.5)
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_xlim(right=last + pd.Timedelta(days=210))
    end = matplotlib.dates.date2num(lstm.index[-1] + pd.Timedelta(days=31))
    ax.set_xticks([t for t in ax.get_xticks() if t <= end])
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
    ax.set_ylabel("Growth of R$ 1, after costs")
    ax.legend(loc="lower left", ncol=2)
    ax.set_title("2022-2023: the LSTM portfolio beat the average stock, but not the CDI")
    _grid(ax)
    _save(fig, "step9_equity.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    article_rmse()
    split_adjustment()
    split_timeline()
    label_vs_volatility()
    signals_by_year()
    label_ablation()
    auc_by_model()
    equity_curves()


if __name__ == "__main__":
    main()
