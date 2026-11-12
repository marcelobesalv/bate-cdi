# bate-cdi

Deep learning to rank Brazilian stocks. Final project (Project 3) of Introduction to
Machine Learning at Insper.

**Question.** Each week, for each of the 100 most liquid stocks on B3: will it beat the
group's median return over the next 21 trading days? We compare classic signals, logistic
regression and gradient boosting against neural networks (MLP, LSTM, 1D CNN), and ask
whether deep learning learns anything from raw price and volume sequences that hand-built
features miss. The best model is then turned into a long-only strategy that parks in CDI
when it has nothing to buy, to be tested in our student fund's backtester.

## Status: validation set (2022-2023), training on 2011-2021

**The sequence models rank best among the fitted models, but none clearly beats the
simplest signal, and none of the differences is statistically significant yet.**

| Model | Inputs | AUC | IC (t-stat) | Precision of the 10 picks | Top-10 excess return (% / month) |
|---|---|---:|---:|---:|---:|
| Momentum 12-1 (no fitting) | 1 signal | 0.524 | 0.058 (0.9) | 47.1% | -0.71 |
| **Low volatility (no fitting)** | 1 signal | **0.553** | 0.113 (1.2) | 52.4% | +0.23 |
| Logistic regression | 16 features | 0.531 | 0.073 (1.5) | 47.9% | +0.10 |
| Gradient boosting | 16 features | 0.533 | 0.077 (1.4) | 49.9% | +0.41 |
| MLP | 16 features | 0.534 | 0.081 (1.6) | 47.8% | -0.07 |
| **LSTM** | 60-day sequences | 0.547 | 0.103 (1.6) | **53.8%** | **+0.80** |
| 1D CNN | 60-day sequences | 0.546 | 0.104 (1.4) | 51.4% | +0.38 |
| LSTM + features | both | 0.536 | 0.084 (1.2) | 50.1% | +0.41 |
| *Coin flip* | | *0.500* | *0* | *50.0%* | *0* |

AUC and IC are computed per date and averaged; the t-statistic uses dates 25 trading days
apart so that labels don't overlap. Networks: average of 5 seeds; validation AUC varies by
at most 0.008 between seeds.

- **Label design mattered more than the model.** A first version asked "will the stock end
  in the top third?". Every model learned to pick volatile stocks, because a volatile
  stock is more likely to land in *both* tails, and in 2022 volatile stocks crashed: AUC
  0.489-0.511 for all models, with negative rank correlation for most
  ([`reports/ablation_top_third/`](reports/ablation_top_third/results_val.md)). Asking
  "will it beat the median?" removes the reward for volatility, and the same logistic
  regression goes from -0.073 to +0.073 in rank correlation.
- **More history mattered too.** Trained on 2018-2021 only, every model was at chance:
  those years sat in the one stretch (2016-2019) when volatile, high-beta stocks won.
  Over 2011-2021 the classic B3 patterns are clear: 12-1 momentum had a positive rank
  correlation with next-month returns in 10 of 11 years.
- **The LSTM is mostly low volatility.** Its scores have a 0.79 rank correlation with the
  plain low-volatility signal. What is left after removing that part is small (rank
  correlation 0.026, t = 1.8). The two sequence models are the only fitted models still
  above chance in 2023 (LSTM 0.522, CNN 0.512); the feature-based ones fall to 0.49.
- **As a strategy, nothing beat the CDI.** CDI paid 12.9% a year over this period. The best
  top-10 portfolio (LSTM) made 5.1% a year with a -10.8% maximum drawdown, against
  -9.2% for all 100 stocks in equal weights and 7.7% for BOVA11. The 200-day trend filter
  helped the three unfitted signals and lowered returns for every fitted model.

Full tables: [`reports/results_val.md`](reports/results_val.md). The test set (2024-2026)
has not been touched.

**Next steps, in order.**
1. Walk-forward retraining (refit every year) instead of one fit on 2011-2021: more
   validation years, so differences between models can become significant.
2. A ranking loss, or a regression on the return rank, instead of classification.
3. Make the networks beat low volatility on its own terms: give them the low-volatility
   signal as an input and check whether the sequence adds anything (the hybrid did not).
4. Exposure rule: replace or remove the trend filter before the fund backtest.

## Run it

Python 3.11+.

```
pip install -r requirements.txt

# 1. data: either download from B3 and Banco Central (50-100 MB per year)...
python -m batecdi.data.download --start 2010
python -m batecdi.data.build
# ...or reuse the files the fund already has
python -m batecdi.data.build --raw-dir path/to/fundoIQF/dados/b3

python -m batecdi.dataset       # 2. universe, features, sequences, labels, splits
python -m batecdi.baselines     # 3. signals, logistic regression, gradient boosting
python -m batecdi.deep          # 4. MLP, LSTM, CNN, hybrid (5 seeds each)
python -m batecdi.report        # 5. reports/results_val.md and reports/equity_val.png
python -m pytest tests          # look-ahead, split and adjustment checks
```

Every setting of the experiment (universe size, horizon, split dates, costs) is in
`batecdi/config.py`.

## How the experiment is built

| Piece | Choice | Why |
|---|---|---|
| Data | B3's official daily files (COTAHIST), all listed stocks | Includes companies that later left the exchange, so no survivorship bias |
| Universe | 100 most liquid stocks on each date, one share class per company, price above R$ 1 | Measured on the previous 63 days only; what the fund could really trade |
| Sample | one (stock, date) pair, one date every 5 trading days | About 100 stocks x 770 weeks (2011-2026) |
| Label | 1 if the 21-day forward return beats the universe median on that date | Removes the market's direction (no model can learn it from ~150 months) and, unlike a top-third label, doesn't reward volatility |
| Timing | features end at the close of day t; the return starts at the open of t+1 | The fund trades at 10:30 the next morning |
| Features | 16 signals (momentum, reversal, volatility, liquidity, beta), ranked across stocks per date | Inputs of the baselines and the MLP |
| Sequences | last 60 days of 5 series: return, market return, high-low range, turnover, overnight gap | Inputs of the LSTM and the CNN; scaled with training statistics only |
| Splits | train to 2021, validation 2022-2023, test 2024 onwards | Same cut as the fund's backtest (`--teste-desde 2024-01-02`) |
| Border | samples whose 21-day label crosses into the next period are dropped | Labels overlap, so adjacent periods would leak otherwise |

**The test set is locked.** No script reads it unless you pass `--final`. Use it once, at
the end, after every choice has been made on validation.

Validation numbers are optimistic for the fitted models: hyperparameters and early
stopping were chosen on that same period. They are for comparing models, not for claiming
performance.

## Known limitations of the data

- **Dividends are not added back.** Labels use price returns for every stock, so high
  dividend payers look slightly worse than they are. The fund's backtester credits
  dividends properly.
- **Splits are partly inferred.** B3's files are not adjusted. Official factors are used
  for 33 tickers (`data/corporate_actions.csv`); for the rest, a split is detected from
  the overnight price jump. Stock dividends below 20% are too small to detect.
- **Large unexplained overnight falls are neutralised** (treated as spin-offs or capital
  reductions, which is what they nearly always are in liquid stocks). Real crashes must be
  listed in `data/genuine_jumps.csv`, which also overrides a detected split or stock
  dividend: a -20% day can look exactly like a 25% stock dividend. Four are listed, each
  checked against news (AMER3 2023, OGXP3 twice in 2013, MNDL4 2011). Every event is
  logged in `reports/data_events.csv`; liquid-stock events for 2010-2016 were reviewed by
  hand, and one remains unverified (CESP6 on 2015-04-30, -20% at the open, neutralised).
- **The CDI series starts in December 2018** (the fund's file). Labels don't use it; it
  only enters the strategy simulation, which runs on 2022 onwards.
- The download script could not be tested from the environment where this was built
  (no access to B3 or Banco Central). The 2010-2016 files were downloaded by hand from
  B3 and read with the same parser, which was checked against the fund's.

## Repository

```
batecdi/
  config.py          every setting of the experiment
  data/cotahist.py   reads B3 files and the CDI
  data/adjust.py     ticker renames and stock splits
  data/build.py      step 1
  dataset.py         step 2
  baselines.py       step 3
  deep.py            step 4 (PyTorch)
  evaluate.py        ranking metrics and strategy simulation
  report.py          step 5
data/                small versioned inputs; raw and processed data are not versioned
docs/pitch_pt.md     the project pitch, in Portuguese
reports/             results and the data-event log
tests/               pipeline checks
```
