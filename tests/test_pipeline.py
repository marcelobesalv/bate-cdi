"""Checks that protect the experiment: no look-ahead, clean splits, correct split adjustment.

    python -m pytest tests            (needs data/processed/, i.e. steps 1 and 2 of the README)
"""
import numpy as np
import pandas as pd
import pytest

from batecdi import config, dataset
from batecdi.data import adjust


@pytest.fixture(scope="module")
def wide():
    return dataset.load_wide()


def test_features_do_not_see_the_future(wide):
    """Scramble every price after a cut-off date: features up to that date must not change."""
    cut = wide["close"].index[1500]
    before = dataset.features(dataset.daily_series(wide))
    rng = np.random.default_rng(0)
    scrambled = {k: v.copy() for k, v in wide.items()}
    for field in ("adj_open", "adj_high", "adj_low", "adj_close", "turnover"):
        future = scrambled[field].index > cut
        noise = rng.uniform(0.5, 2.0, size=scrambled[field].loc[future].shape)
        scrambled[field].loc[future] = scrambled[field].loc[future].to_numpy() * noise
    after = dataset.features(dataset.daily_series(scrambled))
    for name in dataset.FEATURES:
        a, b = before[name].loc[:cut], after[name].loc[:cut]
        assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12), name
    member_a, member_b = dataset.universe(wide), dataset.universe(scrambled)
    assert member_a.loc[:cut].equals(member_b.loc[:cut])


def test_label_starts_after_the_features_end(wide):
    """The forward return of date t must only use prices from t+1 on."""
    fwd = dataset.forward_return(wide, config.HORIZON)
    pos = 1500
    changed = {k: v.copy() for k, v in wide.items()}
    for field in ("adj_open", "adj_close"):
        changed[field].iloc[: pos + 1] *= 3.0                 # change the past, including day t
    assert np.allclose(fwd.iloc[pos].to_numpy(),
                       dataset.forward_return(changed, config.HORIZON).iloc[pos].to_numpy(), equal_nan=True)


def test_splits_do_not_overlap():
    samples = pd.read_parquet(config.PROCESSED_DIR / "samples.parquet")
    train, val, test = (samples[samples["split"] == s] for s in ("train", "val", "test"))
    assert train["label_end"].max() <= pd.Timestamp(config.TRAIN_END) < val["date"].min()
    assert val["label_end"].max() <= pd.Timestamp(config.VAL_END) < test["date"].min()
    for part in (train, val, test):
        by_date = part.groupby("date")["y"].mean()
        assert (by_date - config.TOP_FRACTION).abs().max() < 0.04   # balanced on every date


def test_split_adjustment_removes_the_jump():
    dates = pd.bdate_range("2024-01-01", periods=6)
    df = pd.DataFrame({"ticker": "TEST3", "date": dates, "open": [100, 101, 102, 51.5, 52, 53],
                       "high": [101, 102, 103, 52, 53, 54], "low": [99, 100, 101, 51, 51, 52],
                       "close": [100, 102, 103, 52, 53, 54], "turnover": 1e7})
    events = pd.DataFrame({"ticker": ["TEST3"], "date": [dates[3]], "factor": [2.0], "source": ["test"]})
    out = adjust.adjust(df, events)
    assert np.allclose(out["adj_close"], [50, 51, 51.5, 52, 53, 54])
    assert out["adj_close"].pct_change().abs().max() < 0.03


def test_split_detector_ignores_crashes():
    def row(log_ratio, turnover_ratio=1.0, market_move=0.0, close=None):
        return pd.Series({"log_ratio": log_ratio, "turnover_ratio": turnover_ratio,
                          "market_move": market_move,
                          "log_ratio_close": log_ratio if close is None else close})
    assert adjust.detect_split(row(np.log(2.0))) == 2                      # 2-for-1 split
    assert adjust.detect_split(row(np.log(1.99), market_move=0.23)) is None  # market-wide crash
    assert adjust.detect_split(row(np.log(4.29), turnover_ratio=2.4)) is None  # -77% on bad news
    assert adjust.detect_split(row(np.log(1.10))) is None                  # ordinary -9% gap
