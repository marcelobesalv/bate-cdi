# bate-cdi

Deep learning to rank Brazilian stocks. Final project (Project 3) of Introduction to
Machine Learning at Insper.

**Question.** Each week, for each of the 100 most liquid stocks on B3: will it finish the
next 21 trading days in the top third of the group? We compare classic signals, logistic
regression and gradient boosting against neural networks (MLP, LSTM, 1D CNN), and ask
whether deep learning learns anything from raw price and volume sequences that hand-built
features miss. The best model is then turned into a long-only strategy that parks in CDI
when it has nothing to buy, to be tested in our student fund's backtester.

## Status: first run, validation set (2022-2023)

**No model ranks stocks better than chance yet.** That includes the deep ones.

| Model | Inputs | AUC | Precision of the 10 picks |
|---|---|---:|---:|
| Momentum 12-1 (no fitting) | 1 signal | 0.502 | 32.9% |
| Low volatility (no fitting) | 1 signal | 0.507 | 31.5% |
| Logistic regression | 16 features | 0.498 | 34.5% |
| Gradient boosting | 16 features | 0.499 | 36.0% |
| MLP | 16 features | 0.500 | 32.6% |
| LSTM | 60-day sequences | 0.501 | 34.2% |
| 1D CNN | 60-day sequences | 0.504 | 32.5% |
| LSTM + features | both | 0.498 | 34.6% |
| *Coin flip* | | *0.500* | *33.3%* |

- **Why.** In the training years (2018-2021) volatile, high-beta stocks won, and the
  fitted models learned that. In 2022-2023 the relation reversed: the rank correlation
  between 63-day volatility and next-month return went from +0.03 and +0.06 in 2018 and
  2019 to -0.19 in 2022. Logistic regression scores 0.565 AUC on its own training period
  and 0.498 on validation.
- **Seeds.** Each network was trained with 5 seeds; validation AUC varies by up to 0.006
  between seeds, which is as large as the gaps between models. None of the differences in
  the table is meaningful.
- **As a strategy.** A top-10 portfolio from any model lost to the CDI (12.9% a year) in
  the simulation, and a 200-day market trend filter made every one of them worse: it was
  invested during the falls of 2022 and in cash during the rallies.

Full tables: [`reports/results_val.md`](reports/results_val.md). The test set (2024-2026)
has not been touched.

**Next steps, in order.**
1. More history: the files at hand start in 2017, so the models see four years. Download
   from 2010 and rerun.
2. Retrain as time passes (walk-forward) instead of fitting once on 2018-2021.
3. Then tune the networks, and try a ranking loss instead of classification.
4. Rethink the exposure rule: the trend filter failed its first check.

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
| Label | 1 if the 21-day forward return is in the top third of the universe on that date | Removes the market's direction, which no model can learn from ~100 months |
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
