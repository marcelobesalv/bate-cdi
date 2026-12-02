"""How good is a ranking? Metrics for the classifier and a simple strategy simulation.

A model gives every (stock, date) a score; higher = more likely to beat the universe median.

Ranking metrics (per date, then averaged, because the task is to rank stocks on a date):
  auc          area under the ROC curve, mean over dates (0.50 = coin flip)
  ic           Spearman correlation between score and forward return, mean over dates
  ic_t         t-statistic of the IC on dates ~one horizon apart (non-overlapping labels)
  precision    share of the TOP_K picks with label 1 (base rate = config.TOP_FRACTION)
  excess       mean forward return of the TOP_K picks minus the universe average, per month

The simulation turns scores into a portfolio. It is a quick sanity check, not the fund's
backtester: the student fund's own backtester gives the real verdict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from . import config


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (rankdata(score)[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def ranking_metrics(samples: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    df = samples.assign(score=score)
    rows = []
    for date, g in df.groupby("date"):
        top = g.nlargest(config.TOP_K, "score")
        rows.append({
            "date": date,
            "auc": _auc(g["y"].to_numpy(), g["score"].to_numpy()),
            "ic": spearmanr(g["score"], g["fwd_ret"]).statistic,
            "precision": top["y"].mean(),
            "excess": top["fwd_ret"].mean() - g["fwd_ret"].mean(),
        })
    per_date = pd.DataFrame(rows).set_index("date")
    spaced = per_date["ic"].iloc[::config.REBALANCE_EVERY + 1]     # 25 days apart > 21-day label
    return {
        "auc": per_date["auc"].mean(),
        "ic": per_date["ic"].mean(),
        "ic_t": spaced.mean() / spaced.std(ddof=1) * np.sqrt(len(spaced)),
        "precision": per_date["precision"].mean(),
        "excess": per_date["excess"].mean(),
    }


def _hold_return(wide: dict[str, pd.DataFrame], start: int, end: int, tickers) -> pd.Series:
    """Return of each ticker from the open after `start` to the open after `end`."""
    o, c = wide["adj_open"], wide["adj_close"]
    entry = o.iloc[start + 1][tickers]
    exit_ = o.iloc[end + 1][tickers].fillna(c.iloc[start + 1:end + 1][tickers].ffill().iloc[-1])
    return (exit_ / entry - 1).fillna(0.0)


def simulate(samples: pd.DataFrame, score: np.ndarray, wide: dict[str, pd.DataFrame],
             trend_filter: bool = True, top_k: int = config.TOP_K) -> pd.DataFrame:
    """Every REBALANCE_EVERY sample dates: buy the top_k scores in equal weights at the next
    open, pay costs on what changes, hold until the next rebalance. With the trend filter,
    the portfolio sits in CDI whenever the market closed below its TREND_WINDOW-day average.
    Returns one row per holding period: strategy, cdi, universe, market."""
    df = samples.assign(score=score)
    calendar = wide["adj_close"].index
    market = wide["adj_close"][config.MARKET]
    uptrend = market > market.rolling(config.TREND_WINDOW).mean()
    log_cdi = np.log1p(wide["cdi"].fillna(0)).cumsum()
    dates = sorted(df["date"].unique())[::config.REBALANCE_EVERY]
    held: pd.Series = pd.Series(dtype=float)                 # weights carried into the rebalance
    rows = []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        p0, p1 = calendar.get_loc(d0), calendar.get_loc(d1)
        g = df[df["date"] == d0]
        cdi = np.expm1(log_cdi.iloc[p1] - log_cdi.iloc[p0])
        invested = (not trend_filter) or bool(uptrend.iloc[p0])
        picks = g.nlargest(top_k, "score")["ticker"].tolist() if invested else []
        target = pd.Series(1.0 / top_k, index=picks)
        turnover = target.sub(held, fill_value=0).abs().sum()
        ret = _hold_return(wide, p0, p1, picks) if picks else pd.Series(dtype=float)
        cash = 1 - target.sum()
        gross = float((target * ret).sum()) + cash * cdi
        net = gross - config.COST_PER_SIDE * turnover
        held = (target * (1 + ret)) / (1 + gross) if picks else pd.Series(dtype=float)
        everyone = _hold_return(wide, p0, p1, g["ticker"].tolist())
        rows.append({"date": d0, "strategy": net, "cdi": cdi, "universe": float(everyone.mean()),
                     "market": float(_hold_return(wide, p0, p1, [config.MARKET]).iloc[0]),
                     "invested": invested, "turnover": turnover})
    return pd.DataFrame(rows).set_index("date")


def performance(returns: pd.Series, cdi: pd.Series) -> dict[str, float]:
    """Annualised statistics of a series of holding-period returns."""
    per_year = 252 / (config.STEP * config.REBALANCE_EVERY)
    wealth = (1 + returns).cumprod()
    excess = returns - cdi
    return {
        "return": wealth.iloc[-1] ** (per_year / len(returns)) - 1,
        "vol": returns.std(ddof=1) * np.sqrt(per_year),
        "sharpe": excess.mean() / excess.std(ddof=1) * np.sqrt(per_year) if excess.std() > 0 else np.nan,
        "max_drawdown": float((wealth / wealth.cummax() - 1).min()),
        "beats_cdi": float((returns > cdi).mean()),
    }
