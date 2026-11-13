"""How the classic signals behaved, year by year (train and validation years only).

    python -m batecdi.signals

For each feature: Spearman rank correlation between the feature and the next 21-day
return across the universe, on every sample date, averaged by calendar year. Positive =
stocks with a high value of the feature did better. Writes reports/signal_ic_by_year.md.
The test years are not read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, dataset

SHOWN = {"mom_252_21": "Momentum 12-1", "mom_21": "Last month's return", "vol_63": "Volatility (63 days)",
         "beta_126": "Beta", "max_ret_21": "Best day of the month", "liquidity": "Liquidity"}


def main() -> None:
    samples = pd.read_parquet(config.PROCESSED_DIR / "samples.parquet")
    x = np.load(config.PROCESSED_DIR / "dataset.npz")["x_tab"]
    keep = samples["split"].isin(["train", "val"]).to_numpy()
    samples, x = samples[keep].copy(), x[keep]
    table = {}
    for feature, label in SHOWN.items():
        samples["f"] = x[:, dataset.FEATURES.index(feature)]
        ic = samples.groupby("date")[["f", "fwd_ret"]].corr(method="spearman").xs("f", level=1)["fwd_ret"]
        table[label] = ic.groupby(ic.index.year).mean()
    table = pd.DataFrame(table).rename_axis("Year")
    train_years = table.loc[: pd.Timestamp(config.TRAIN_END).year]
    table.loc["Mean, train years"] = train_years.mean()
    table.loc["Train years > 0"] = (train_years > 0).sum().astype(int).astype(str) + f" / {len(train_years)}"
    text = ("# Rank correlation of each signal with the next month's return, by year\n\n"
            "Train years: 2011-2021. Validation: 2022-2023.\n\n"
            + table.map(lambda v: v if isinstance(v, str) else f"{v:+.3f}").to_markdown() + "\n")
    (config.REPORTS_DIR / "signal_ic_by_year.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
