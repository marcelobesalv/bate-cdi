"""Step 2: clean panel -> supervised dataset (data/processed/dataset.npz + samples.parquet).

    python -m batecdi.dataset

One sample = (stock, date). Everything on the feature side uses data up to the close of
`date`; the label looks at the next HORIZON days, starting at the next open, which is when
the fund would trade (10:30 the next morning; the fund's backtest uses the open).

  universe   the UNIVERSE_SIZE most liquid stocks on `date`, measured on past data only
  features   16 hand-built signals, ranked across the universe on each date
  sequence   the last SEQ_LEN days of 5 daily series, for the LSTM / CNN
  label      1 if the stock's forward return beats the universe median (config.TOP_FRACTION)
  split      train / val / test by date, with samples dropped at each border when their
             label window crosses into the next period (no overlap between periods)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FEATURES = ["mom_5", "mom_21", "mom_63", "mom_126", "mom_252_21", "vol_21", "vol_63",
            "range_21", "max_ret_21", "dist_high_252", "overnight_21", "liquidity",
            "turnover_trend", "amihud_63", "beta_126", "idio_vol_126"]
CHANNELS = ["ret", "market_ret", "range", "turnover", "overnight"]


def load_wide() -> dict[str, pd.DataFrame]:
    """The panel as one (date x ticker) table per field, on the market calendar."""
    panel = pd.read_parquet(config.PROCESSED_DIR / "panel.parquet")
    wide = {c: panel.pivot(index="date", columns="ticker", values=c)
            for c in ("adj_open", "adj_high", "adj_low", "adj_close", "close", "turnover")}
    wide["cdi"] = pd.read_parquet(config.PROCESSED_DIR / "cdi.parquet")["cdi"].reindex(wide["close"].index)
    return wide


def universe(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Boolean (date x ticker): member of the investable universe on that date."""
    close, turnover = wide["close"].drop(columns=config.MARKET), wide["turnover"].drop(columns=config.MARKET)
    liquidity = turnover.fillna(0).rolling(config.LIQUIDITY_WINDOW).median()
    history = close.notna().rolling(config.MIN_HISTORY).sum()
    eligible = (close >= config.MIN_PRICE) & (history >= 0.95 * config.MIN_HISTORY) & (liquidity > 0)
    liquidity = liquidity.where(eligible)
    company = liquidity.columns.str[:4]                      # PETR3/PETR4 -> one company
    best_class = liquidity.T.groupby(company).transform("max").T
    liquidity = liquidity.where(liquidity == best_class)
    return liquidity.rank(axis=1, ascending=False, method="first") <= config.UNIVERSE_SIZE


def daily_series(wide: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Daily inputs shared by the hand-built features and the sequences."""
    c = wide["adj_close"].ffill(limit=5)
    ret = np.log(c / c.shift(1))
    market_ret = ret[config.MARKET]
    turnover = wide["turnover"].fillna(0)
    typical = turnover.rolling(config.LIQUIDITY_WINDOW).median().shift(1)
    return {
        "close": c,
        "ret": ret,
        "market_ret": pd.DataFrame({t: market_ret for t in c.columns}),
        "range": np.log(wide["adj_high"] / wide["adj_low"]),
        "turnover": np.log((turnover + 1) / (typical + 1)),
        "overnight": np.log(wide["adj_open"] / c.shift(1)),
        "raw_turnover": turnover,
    }


def features(d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    c, ret, mkt, turnover = d["close"], d["ret"], d["ret"][config.MARKET], d["raw_turnover"]
    cov = ret.rolling(126).cov(mkt)
    beta = cov.div(mkt.rolling(126).var(), axis=0)
    resid = ret.sub(beta.mul(mkt, axis=0))
    return {
        "mom_5": c / c.shift(5) - 1,
        "mom_21": c / c.shift(21) - 1,
        "mom_63": c / c.shift(63) - 1,
        "mom_126": c / c.shift(126) - 1,
        "mom_252_21": c.shift(21) / c.shift(252) - 1,         # classic 12-1 momentum
        "vol_21": ret.rolling(21).std(),
        "vol_63": ret.rolling(63).std(),
        "range_21": np.sqrt((d["range"] ** 2).rolling(21).mean()),   # Parkinson-style volatility
        "max_ret_21": ret.rolling(21).max(),                  # lottery-like stocks
        "dist_high_252": c / c.rolling(252).max() - 1,
        "overnight_21": d["overnight"].rolling(21).sum(),
        "liquidity": np.log(turnover.rolling(63).median() + 1),
        "turnover_trend": np.log((turnover.rolling(21).mean() + 1) / (turnover.rolling(126).mean() + 1)),
        "amihud_63": np.log((ret.abs() / (turnover + 1)).rolling(63).mean() + 1e-12),
        "beta_126": beta,
        "idio_vol_126": resid.rolling(126).std(),
    }


def forward_return(wide: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """Return from the open of t+1 to the open of t+1+horizon. A stock that stops trading
    inside the window is sold at its last close."""
    o, c = wide["adj_open"], wide["adj_close"]
    entry = o.shift(-1)
    exit_ = o.shift(-(1 + horizon)).fillna(c.ffill().shift(-horizon))
    return exit_ / entry - 1


def forward_cdi(cdi: pd.Series, horizon: int) -> pd.Series:
    """CDI earned over the same window (the nights from t+1 to t+horizon)."""
    known = cdi.ffill().notna()                      # before the first CDI date: unknown
    growth = np.log1p(cdi.fillna(0)).rolling(horizon).sum().shift(-horizon)
    return np.expm1(growth).where(known)


def build() -> None:
    wide = load_wide()
    calendar = wide["close"].index
    member = universe(wide)
    d = daily_series(wide)
    feats = features(d)
    fwd = forward_return(wide, config.HORIZON)
    fwd_cdi = forward_cdi(wide["cdi"], config.HORIZON)

    first = config.MIN_HISTORY
    positions = np.arange(first, len(calendar) - config.HORIZON - 1, config.STEP)
    rows, tab, seq = [], [], []
    for pos in positions:
        date = calendar[pos]
        tickers = member.columns[member.iloc[pos].to_numpy()]
        f = pd.DataFrame({name: frame.iloc[pos][tickers] for name, frame in feats.items()})
        r = fwd.iloc[pos][tickers]
        ok = f.notna().all(axis=1) & r.notna()
        tickers, f, r = tickers[ok.to_numpy()], f[ok], r[ok]
        if len(tickers) < 30:
            continue
        ranked = f.rank(pct=True) - 0.5                       # each feature in [-0.5, 0.5] per date
        pct = r.rank(pct=True)
        window = slice(pos - config.SEQ_LEN + 1, pos + 1)
        s = np.stack([d[ch].iloc[window][tickers].to_numpy().T for ch in CHANNELS], axis=-1)
        rows.append(pd.DataFrame({
            "date": date, "ticker": tickers, "label_end": calendar[pos + 1 + config.HORIZON],
            "fwd_ret": r.to_numpy(), "fwd_cdi": fwd_cdi.iloc[pos],
            "y": (pct > 1 - config.TOP_FRACTION).astype(int).to_numpy(),
        }))
        tab.append(ranked.to_numpy())
        seq.append(s)

    samples = pd.concat(rows, ignore_index=True)
    samples["split"] = "test"
    train_end, val_end = pd.Timestamp(config.TRAIN_END), pd.Timestamp(config.VAL_END)
    samples.loc[samples["date"] <= val_end, "split"] = "val"
    samples.loc[samples["date"] <= train_end, "split"] = "train"
    crosses = ((samples["split"] == "train") & (samples["label_end"] > train_end)) | \
              ((samples["split"] == "val") & (samples["label_end"] > val_end))
    samples.loc[crosses, "split"] = "purged"

    x_tab = np.concatenate(tab).astype(np.float32)
    x_seq = np.nan_to_num(np.concatenate(seq), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    train = (samples["split"] == "train").to_numpy()
    mean, std = x_seq[train].mean(axis=(0, 1)), x_seq[train].std(axis=(0, 1))
    x_seq = np.clip((x_seq - mean) / std, -5, 5)              # scaled with TRAIN statistics only

    np.savez_compressed(config.PROCESSED_DIR / "dataset.npz", x_tab=x_tab, x_seq=x_seq)
    samples.to_parquet(config.PROCESSED_DIR / "samples.parquet", index=False)
    by_split = samples.groupby("split").agg(samples=("y", "size"), dates=("date", "nunique"),
                                            first=("date", "min"), last=("date", "max"),
                                            positive=("y", "mean"))
    print(by_split.round(3).to_string())


def load(split: str):
    """(samples, x_tab, x_seq) for one split: 'train', 'val' or 'test'."""
    samples = pd.read_parquet(config.PROCESSED_DIR / "samples.parquet")
    data = np.load(config.PROCESSED_DIR / "dataset.npz")
    mask = (samples["split"] == split).to_numpy()
    return samples[mask].reset_index(drop=True), data["x_tab"][mask], data["x_seq"][mask]


if __name__ == "__main__":
    build()
