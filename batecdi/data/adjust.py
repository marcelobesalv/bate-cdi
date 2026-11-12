"""Make raw B3 prices comparable through time: ticker renames and stock splits.

COTAHIST prices are raw. A 2-for-1 split shows up as a fake -50% return, and a renamed
company (VVAR3 -> VIIA3 -> BHIA3) shows up as one stock dying and another being born.
Both would poison features and labels, so this module fixes what it can and flags the rest:

1. `stitch_renames`: joins two tickers when one stops trading the day before the other
   starts, at about the same price and liquidity.
2. `find_splits`: the split factor for each event. Official B3 factors are used where we
   have them (data/corporate_actions.csv); elsewhere splits are detected from the overnight
   price jump, which must match a standard ratio on a day with ordinary turnover and no
   market-wide dislocation (so that a crash at the open is never mistaken for a split).
3. `adjust`: divides prices before each event by its factor.
4. Any other overnight jump above `BREAK_JUMP` is neutralised and listed for review in
   reports/data_events.csv, unless data/genuine_jumps.csv says it was a real crash.

Cash dividends are not adjusted: labels use price returns for every stock (see README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLIT_FACTORS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50, 100]
BONUS_FACTORS = [1.2, 1.25, 1.3, 4 / 3, 1.4, 1.5]       # stock dividends of 20% to 50%
REVERSE_FACTORS = [1 / n for n in (2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 100, 200, 500, 1000)]
BREAK_JUMP = np.log(1.6)        # overnight fall that cannot be an ordinary price move
DISLOCATION = 0.02              # median overnight move of liquid stocks on a "crash open" day
LIQUID = 5e6                    # R$ median daily turnover to count as liquid


def stitch_renames(df: pd.DataFrame, calendar: pd.DatetimeIndex,
                   max_gap: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename old tickers to their successor. Returns (data, table of renames)."""
    nxt = pd.Series(calendar[1:], index=calendar[:-1])
    g = df.groupby("ticker")
    first = g.head(1).set_index("ticker")
    last = g.tail(1).set_index("ticker")
    med = g["turnover"].apply(lambda s: s.tail(21).median()).rename("last_turnover")
    med_first = g["turnover"].apply(lambda s: s.head(21).median()).rename("first_turnover")
    old = last.join(med)
    old = old[(old["date"] < calendar[-1]) & (old["last_turnover"] > 1e6)]
    old = old.assign(handover=old["date"].map(nxt))
    new = first.join(med_first).reset_index().rename(columns={"ticker": "new"})
    pairs = old.reset_index().merge(new, left_on="handover", right_on="date", suffixes=("_old", "_new"))
    pairs = pairs[pairs["ticker"].str[:4] != pairs["new"].str[:4]]
    gap = np.log(pairs["open_new"].where(pairs["open_new"] > 0, pairs["close_new"]) / pairs["close_old"])
    liq = np.log(pairs["first_turnover"] / pairs["last_turnover"])
    pairs = pairs[(gap.abs() <= max_gap) & (liq.abs() <= np.log(5))]
    pairs = pairs[~pairs["ticker"].duplicated(keep=False) & ~pairs["new"].duplicated(keep=False)]
    renames = pairs[["ticker", "new", "handover"]].rename(columns={"ticker": "old"})
    mapping = dict(zip(renames["old"], renames["new"]))
    for old_t in list(mapping):                 # chains: A -> B -> C
        while mapping[old_t] in mapping:
            mapping[old_t] = mapping[mapping[old_t]]
    out = df.assign(ticker=df["ticker"].replace(mapping))
    return out.sort_values(["ticker", "date"]).reset_index(drop=True), renames.reset_index(drop=True)


def overnight(df: pd.DataFrame) -> pd.DataFrame:
    """Per row: previous close / open, turnover relative to the previous 21 days, and the
    market-wide median overnight move of liquid stocks on that date."""
    g = df.groupby("ticker")
    prev = g["close"].shift(1)
    opening = df["open"].where(df["open"] > 0, df["close"])
    base = g["turnover"].transform(lambda s: s.shift(1).rolling(21, min_periods=5).median())
    out = pd.DataFrame({
        "ticker": df["ticker"], "date": df["date"],
        "log_ratio": np.log(prev / opening),
        "log_ratio_close": np.log(prev / df["close"]),
        "turnover_ratio": df["turnover"] / base,
        "base_turnover": base,
    })
    liquid = out[out["base_turnover"] >= LIQUID]
    market = liquid.groupby("date")["log_ratio"].median().rename("market_move")
    return out.join(market, on="date")


def _nearest(log_ratio: float, factors: list[float], tol: float) -> float | None:
    dist = [abs(log_ratio - np.log(f)) for f in factors]
    i = int(np.argmin(dist))
    return factors[i] if dist[i] <= tol else None


def detect_split(row) -> float | None:
    """Split factor implied by one overnight jump, or None."""
    lr, to, mkt = row.log_ratio, row.turnover_ratio, row.market_move
    if not np.isfinite(lr) or abs(lr) < np.log(1.17):
        return None
    if np.isfinite(mkt) and abs(mkt) > DISLOCATION:      # crash/rally at the open: judge the
        lr = lr - mkt                                   # stock's own move, and accept only
        if abs(lr) < np.log(2.5):                       # jumps no market move can explain
            return None
    to = to if np.isfinite(to) else 1.0
    if lr > np.log(1.75):                               # split
        tol = 0.06 if lr > np.log(4.5) else (0.05 if to < 2 else 0.035)
        return _nearest(lr, SPLIT_FACTORS, tol) if to < 4 else None
    if lr > 0:                                          # stock dividend (bonus shares)
        f = _nearest(lr, BONUS_FACTORS, 0.02)
        ok = f and to < 2.5 and abs(row.log_ratio_close - np.log(f)) <= 0.06
        return f if ok else None
    return _nearest(lr, REVERSE_FACTORS, 0.12)          # reverse split (penny stocks: rounding)


def find_splits(df: pd.DataFrame, known: pd.DataFrame | None = None,
                genuine: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per event: ticker, date (first day at the new price), factor, source.

    source = "official"    factor published by B3 (data/corporate_actions.csv)
             "detected"    overnight jump that matches a standard split ratio
             "unexplained" any other overnight jump above BREAK_JUMP on a day without a
                           market-wide move. In liquid stocks these are almost always
                           spin-offs, capital reductions or odd-ratio splits, so the jump is
                           neutralised (factor = observed ratio). Real crashes must be listed
                           in data/genuine_jumps.csv to be kept (e.g. AMER3, 2023-01-12);
                           that list also overrides "detected" events.
    """
    ov = overnight(df)
    jumps = ov[ov["log_ratio"].abs() >= np.log(1.17)].copy()
    jumps["factor"] = [detect_split(r) for r in jumps.itertuples()]
    detected = jumps.dropna(subset=["factor"])[["ticker", "date", "factor"]].assign(source="detected")

    rows = []
    if known is not None and len(known):
        # the official record gives the last day with rights; the event is the next trading day
        for ticker, grp in df[df["ticker"].isin(known["ticker"])].groupby("ticker"):
            dates = grp["date"].to_numpy()
            for ev in known[known["ticker"] == ticker].itertuples():
                i = np.searchsorted(dates, np.datetime64(ev.last_cum_date), side="right")
                if 0 < i < len(dates):
                    rows.append((ticker, pd.Timestamp(dates[i]), ev.factor, "official"))
    official = pd.DataFrame(rows, columns=["ticker", "date", "factor", "source"])
    official["date"] = pd.to_datetime(official["date"])

    big = ov[(ov["log_ratio"] >= BREAK_JUMP) | (ov["log_ratio"] <= -np.log(2.5))]
    big = big[~(big["market_move"].abs() > DISLOCATION)]
    unexplained = pd.DataFrame({"ticker": big["ticker"], "date": big["date"],
                                "factor": np.exp(big["log_ratio"]), "source": "unexplained"})
    if genuine is not None and len(genuine):
        keep = set(zip(genuine["ticker"], pd.to_datetime(genuine["date"])))
        unexplained = unexplained[[k not in keep for k in zip(unexplained["ticker"], unexplained["date"])]]
        # a real fall can also look like a stock dividend (OGXP3 -20% on 2013-09-09)
        detected = detected[[k not in keep for k in zip(detected["ticker"], detected["date"])]]

    # priority: official > detected > unexplained; one event per ticker within 3 calendar days
    events = pd.concat([f for f in (official, detected, unexplained) if len(f)], ignore_index=True)
    events["rank"] = events["source"].map({"official": 0, "detected": 1, "unexplained": 2})
    events = events.sort_values(["ticker", "rank", "date"]).reset_index(drop=True)
    kept: list[int] = []
    seen: dict[str, list[pd.Timestamp]] = {}
    for i, ev in enumerate(events.itertuples()):
        near = any(abs((ev.date - d).days) <= 3 for d in seen.get(ev.ticker, []))
        if not near:
            kept.append(i)
            seen.setdefault(ev.ticker, []).append(ev.date)
    events = events.iloc[kept].drop(columns="rank")
    return events.sort_values(["ticker", "date"]).reset_index(drop=True)


def adjust(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Adds adj_open/high/low/close: prices before each event divided by its factor, so the
    whole series is in today's share units. Turnover in R$ needs no adjustment."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    factor = pd.Series(1.0, index=df.index)
    if len(events):
        ev = events.groupby(["ticker", "date"])["factor"].prod().rename("f").reset_index()
        merged = df[["ticker", "date"]].merge(ev, how="left", on=["ticker", "date"])
        f = merged["f"].fillna(1.0)
        # factor applying to row t = product of the factors of all LATER events of that ticker
        rev = f.iloc[::-1].groupby(df["ticker"].iloc[::-1]).cumprod().iloc[::-1]
        factor = rev / f
    for col in ("open", "high", "low", "close"):
        df[f"adj_{col}"] = df[col] / factor
    return df
