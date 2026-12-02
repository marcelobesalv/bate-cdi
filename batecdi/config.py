"""Project-wide settings. Every number that defines the experiment lives here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # COTAHIST files + cdi.json (not versioned)
PROCESSED_DIR = ROOT / "data" / "processed"  # panel and dataset built from them (not versioned)
REPORTS_DIR = ROOT / "reports"
KNOWN_EVENTS = ROOT / "data" / "corporate_actions.csv"  # official B3 factors (versioned)

# --- universe -------------------------------------------------------------------------------
UNIVERSE_SIZE = 100          # most liquid stocks at each date, one share class per company
LIQUIDITY_WINDOW = 63        # trading days used to measure liquidity (median R$ traded)
MIN_PRICE = 1.0              # raw close; penny stocks stay out
MIN_HISTORY = 273            # trading days needed to compute every feature (252 + 21)
MARKET = "BOVA11"            # Ibovespa ETF: market return and trend filter

# --- samples and labels ---------------------------------------------------------------------
HORIZON = 21                 # label horizon in trading days (about one month)
STEP = 5                     # one sample date every 5 trading days (weekly)
SEQ_LEN = 60                 # trading days fed to the sequence models
TOP_FRACTION = 1 / 2         # label = 1 if the stock beats the universe median.
# A "top third" label (1/3) was tried first and rewards volatility instead of expected
# return: a volatile stock is more likely to land in BOTH tails. See README, "Label".

# --- time splits (aligned with the student fund's backtest, whose test starts 2024-01-02) --
TRAIN_END = "2021-12-31"
VAL_END = "2023-12-31"       # validation: 2022-2023; test: 2024 onwards (locked, see README)

# --- strategy simulation --------------------------------------------------------------------
TOP_K = 10                   # stocks held
REBALANCE_EVERY = 4          # in sample dates: 4 x 5 = 20 trading days
COST_PER_SIDE = 0.0012       # 2.3 bps B3 fees + 10 bps slippage (the fund's cost settings, mid liquidity)
TREND_WINDOW = 200           # market trend filter: BOVA11 above its 200-day average

SEEDS = [0, 1, 2, 3, 4]
