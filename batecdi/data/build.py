"""Step 1: raw B3 files -> clean daily panel (data/processed/panel.parquet).

    python -m batecdi.data.build                      # reads data/raw/
    python -m batecdi.data.build --raw-dir path/to/the/fund/b3-cache

Also writes reports/data_events.csv: every rename, split and neutralised jump, for review.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .. import config
from . import adjust, cotahist


def build(raw_dir: Path) -> pd.DataFrame:
    raw = cotahist.load_stocks(raw_dir, config.MARKET)
    calendar = pd.DatetimeIndex(sorted(raw.loc[raw["ticker"] == config.MARKET, "date"].unique()))
    raw = raw[raw["date"].isin(calendar)]
    stitched, renames = adjust.stitch_renames(raw, calendar)
    known = pd.read_csv(config.KNOWN_EVENTS, parse_dates=["last_cum_date"])
    genuine = pd.read_csv(config.ROOT / "data" / "genuine_jumps.csv", parse_dates=["date"])
    events = adjust.find_splits(stitched, known, genuine)
    panel = adjust.adjust(stitched, events)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(config.PROCESSED_DIR / "panel.parquet", index=False)
    cotahist.load_cdi(raw_dir).to_frame().to_parquet(config.PROCESSED_DIR / "cdi.parquet")
    log = pd.concat([
        events.assign(detail=events["factor"].round(4).astype(str))[["ticker", "date", "source", "detail"]],
        renames.rename(columns={"new": "ticker", "handover": "date"})
               .assign(source="rename", detail=lambda d: "was " + d["old"])[["ticker", "date", "source", "detail"]],
    ]).sort_values(["date", "ticker"])
    log.to_csv(config.REPORTS_DIR / "data_events.csv", index=False, date_format="%Y-%m-%d")
    print(f"panel: {len(panel):,} rows, {panel['ticker'].nunique()} tickers, "
          f"{calendar[0].date()} to {calendar[-1].date()}")
    print(f"renames: {len(renames)}; events: {events['source'].value_counts().to_dict()}")
    return panel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    build(ap.parse_args().raw_dir)


if __name__ == "__main__":
    main()
