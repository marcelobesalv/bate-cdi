# bate-cdi

Deep learning to rank Brazilian stocks. Final project (Project 3) of Introduction to
Machine Learning at Insper.

**Question.** Each week, for each of the 100 most liquid stocks on B3: will it beat the
group's median return over the next 21 trading days? We compare classic signals, logistic
regression and gradient boosting against neural networks (MLP, LSTM, 1D CNN), and ask
whether deep learning learns anything from raw price and volume sequences that hand-built
features miss. The best model is then turned into a long-only strategy that parks in CDI
when it has nothing to buy, to be tested in our student fund's backtester.

**Where it started.** As agreed with the professor, the starting point is the simple model
of [Stock Price Prediction with PyTorch](https://medium.com/swlh/stock-price-prediction-with-pytorch-37f52ae84632)
(R. Saldanha, 2020): an LSTM and a GRU that predict tomorrow's price of one stock. Step 1
below replicates it on PETR4; every step after that explains one change and why it was
made.

## Where things stand

| Part | Status |
|---|---|
| Step 1: the article's model on one stock | Done: it does no better than "tomorrow = today" |
| Data: 839 B3 tickers, 2010-2026, splits and renames fixed | Done |
| Training set (2011-2021, 53,491 samples) | Done: every model trained |
| Validation set (2022-2023, 9,599 samples) | Done: every model scored, all choices made here |
| Test set (2024-2026, 13,795 samples) | Built but **locked**: not scored yet, on purpose (see step 10) |
| Walk-forward retraining, ranking loss | Next |
| Fund backtest of the best model | After the class project |

**Headline result (validation).** The networks that read the raw 60-day sequences (LSTM,
1D CNN) are the best fitted models, with AUC 0.547 and 0.546 against about 0.53 for logistic
regression, gradient boosting and the MLP. None beats the simplest signal, low volatility
(AUC 0.553), and none of the differences is statistically significant with two years of
validation. As a strategy nothing beat the CDI in 2022-2023 (12.9% a year); the best
portfolio (LSTM) made 5.1% a year against 7.7% for BOVA11.

### How the pieces fit together

```mermaid
flowchart LR
    A["<b>Steps 1-2</b><br/>Article's LSTM<br/>on one stock"] -->|"what it gets wrong<br/>sets every decision"| B["<b>Step 3</b><br/>B3 data<br/>839 tickers, 2010-2026"]
    B --> C["<b>Step 4</b><br/>100 stocks, weekly<br/>16 features +<br/>60-day sequences"]
    C --> D["<b>Step 5</b><br/>Train 2011-21<br/>Validation 2022-23<br/>Test 2024-26"]
    D --> E["<b>Step 6</b><br/>Baselines vs<br/>MLP, LSTM, CNN"]
    E --> F["<b>Steps 7-9</b><br/>Ranking metrics<br/>+ portfolio vs CDI"]
    F -.-> G["<b>Step 10</b><br/>Test set once,<br/>then the fund"]
```

---

## The project, step by step

### Step 1. Starting point: the article's model on one stock

The professor suggested starting from the article above and expanding it. The article
predicts Amazon's closing price; here the same code runs on **PETR4**, the most traded
stock on B3. Everything follows the article exactly
([`batecdi/article.py`](batecdi/article.py)):

| | The article's setup, reproduced |
|---|---|
| Data | one stock, daily close price (here PETR4, 2010-2023) |
| Scaling | `MinMaxScaler(feature_range=(-1, 1))` fitted on the whole series |
| Input / target | windows of 20 days: the first 19 prices are the input, the 20th is the target |
| Split | last 20% of windows for test, in time order (train 2010-02 to 2021-03, test 2021-03 to 2023-12) |
| Models | LSTM and GRU: 1 input, 32 hidden units, 2 layers, linear layer on the last step |
| Training | MSE loss, Adam with learning rate 0.01, 100 epochs, full batch |

Only data up to 2023 is used: 2024 onwards is the project's locked test period (step 5).

The networks seem to work. On the test period their forecasts lie right on top of the
actual price:

![Forecasts over the whole test period](reports/step1_article/prices_test.png)

This is exactly how the article presents its result, and it is misleading.

### Step 2. What the starting point gets wrong

Each check below is in [`reports/step1_article/results.md`](reports/step1_article/results.md)
(3 seeds per model, mean ± standard deviation).

**1. It loses to the simplest possible forecast.** "Tomorrow's price = today's price"
needs no model at all, and it is more accurate than both networks:

| Model | RMSE train (R$) | RMSE test (R$) | Direction of the move right (test) |
|---|---:|---:|---:|
| LSTM (article) | 0.733 ± 0.041 | 1.041 ± 0.022 | 49.8% |
| GRU (article) | 0.557 ± 0.003 | 0.793 ± 0.009 | 49.0% |
| **Persistence: tomorrow = today** | **0.536** | **0.744** | - |

![Test RMSE of the article's networks against persistence](reports/figures/step2_rmse.png)

**2. The forecast is yesterday's price, a day late.** Zooming in on the last 60 test days
shows it: both networks trail the actual price by about one day. A price series moves
little from one day to the next, so copying the last value already gives a low error and a
chart that looks perfect from far away.

![Last 60 test days](reports/step1_article/prices_test_last60.png)

**3. It cannot tell up from down.** The networks got the direction of the next day's move
right on 49-50% of test days. PETR4 went up on 54% of those days, so "always up" would
have done better. For anyone who trades, direction is what matters.

**4. The scaler sees the test data.** The article fits the scaler on the whole series, so
the minimum and maximum of the test period leak into training. Fitting it on the training
part only is the correct version; here it barely changes the numbers (LSTM test RMSE
1.075 ± 0.048, GRU 0.789 ± 0.007), because PETR4's test prices stayed inside its training
range. On another stock it could matter a lot. From here on, every scaler is fitted on
training data only.

**5. Predicting returns instead of prices removes the illusion.** Same networks, same
training, but the target is tomorrow's return (what an investor earns):

| Model | RMSE of the daily return | Direction right | Correlation with the actual return |
|---|---:|---:|---:|
| LSTM | 0.030 ± 0.004 | 50.1% | -0.03 |
| GRU | 0.030 ± 0.000 | 50.4% | +0.02 |
| Forecast of zero (no change) | 0.025 | - | - |

No skill at all: worse than predicting zero, coin-flip direction, zero correlation.

**6. One stock is too little data.** A single stock gives about 2,750 daily training
samples, but consecutive days are nearly the same sample. At a monthly horizon there are
only about 130 independent observations in 2011-2021, far too few for a neural network.

**What changes, and why.** Each problem above maps to one decision in the rest of the
project:

| Problem in the starting point | Decision |
|---|---|
| Price level is predictable only by copying it | Predict **returns**, never prices |
| Next-day moves are noise | Predict over **21 trading days** (about a month) |
| One stock, few independent samples | Pool **the 100 most liquid B3 stocks** into one model |
| The market's direction can't be learned from ~150 months | Predict **relative** performance: will the stock beat the median of the 100? |
| Scaler fitted on all data | Every statistic computed on training data only, checked by a test |
| Judged by a chart and RMSE | Judged against simple baselines, per-date ranking metrics, and a simulated portfolio with costs |
| Only the closing price | Add range, volume, overnight gap and the market's return as inputs |

### Step 3. Data for the whole market

Source: B3's official daily files (COTAHIST), one per year, 2010-2026: 1.4 million daily
records for 839 tickers ([`batecdi/data/`](batecdi/data/)). Using the official files
instead of a site like Yahoo matters because they include every company that was ever
listed, including those that later went bankrupt or were bought, so there is no
survivorship bias.

The raw files need cleaning before any model can use them:

- **Ticker renames.** A company that changes ticker (VVAR3, then VIIA3, then BHIA3) looks
  like one stock dying and another being born. Renames are joined automatically when one
  ticker stops trading the day before another starts at the same price and liquidity
  (53 found).
- **Stock splits.** B3's prices are not adjusted: a 2-for-1 split looks like a -50% day.
  Official factors are used where available (29 events in 23 tickers, 2017-2026, from the
  fund's B3 events file). Elsewhere a split is detected when the overnight jump matches a
  standard ratio on a day with normal volume and no market-wide move (2,346 found, mostly
  in small stocks). Prices before each event are then divided by its factor. Without this,
  every split would teach the model a crash that never happened:

  ![MGLU3 raw and adjusted prices around two splits](reports/figures/step3_split_adjustment.png)
- **Unexplained jumps.** Any other overnight fall larger than 37% (or rise larger than
  150%) is treated as a spin-off or capital reduction and neutralised (315 cases). A real
  crash would be removed this way, so `data/genuine_jumps.csv` lists the verified ones that
  must be kept.
- **Hand review.** Events in liquid stocks were reviewed by hand. Three real crashes had been
  mistaken for stock dividends and are now kept as real moves (OGXP3 twice in 2013, MNDL4
  in July 2011), along with AMER3 in January 2023. Every event is logged in
  [`reports/data_events.csv`](reports/data_events.csv).
- **CDI.** Daily rate from Banco Central (the fund's file, December 2018 onwards). It is
  only used to simulate the strategy (2022 onwards), never in the labels.

### Step 4. Turning prices into a learning problem

[`batecdi/dataset.py`](batecdi/dataset.py) builds one sample per (stock, date), with one
date every 5 trading days: 77,684 samples.

- **Universe.** On each date, the 100 most liquid stocks (median R$ traded over the
  previous 63 days), one share class per company (PETR4 or PETR3, not both), price above
  R$ 1 and at least a year of history. Measured with past data only, so it is the universe
  an investor really had on that date.
- **Timing.** Inputs end at the close of day t. The return starts at the **open of t+1**,
  because the fund only trades the next morning. Using day t's close for both would let
  the model "trade" at a price it used to decide.

  ```mermaid
  flowchart LR
      I["<b>Inputs</b><br/>60 trading days<br/>up to the close of day t"] --> T(["Decision<br/>after the close of t"])
      T --> L["<b>Label</b><br/>return from the open of t+1<br/>to the open of t+22<br/>vs the median of the 100"]
  ```
- **Label.** 1 if the stock's return over the next 21 trading days beats the median of
  the universe on that date, 0 otherwise. Half the stocks are 1 on every date. This
  removes the market's direction: in a crash the stocks that fell least are still 1.
  (Step 8 explains why "beat the median" and not "end in the top third".)
- **16 hand-built features**, the classic signals of the asset pricing literature, each
  ranked across the 100 stocks on every date (scaled to -0.5 to +0.5):

  | Group | Features |
  |---|---|
  | Momentum | return over 5, 21, 63, 126 days; 12-month return skipping the last month (12-1) |
  | Risk | volatility over 21 and 63 days; high-low range; beta and idiosyncratic volatility over 126 days |
  | Extremes | best day of the last month; distance to the 1-year high |
  | Trading | liquidity; turnover trend; illiquidity (Amihud); overnight gaps over the last month |

- **Raw sequences** for the LSTM and CNN, the direct descendant of the article's input:
  instead of 19 prices of one series, the last **60 days of 5 series** per stock: daily
  return, market return (BOVA11), high-low range, volume relative to normal, and overnight
  gap. Each series is standardised with the mean and standard deviation of the training
  set only.

### Step 5. Train, validation and test

| Split | Dates | Samples | Used for |
|---|---|---:|---|
| Train | 2011-02 to 2021-11 | 53,491 | fitting every model |
| Validation | 2022-01 to 2023-11 | 9,599 | choosing hyperparameters, early stopping, comparing models |
| Test | 2024-01 to 2026-09 | 13,795 | **one final evaluation, at the very end** |

![Samples per year in each split](reports/figures/step5_splits.png)

- **Split by time, never at random.** A random split would train on 2023 and test on 2015.
- **Purged borders.** Labels look 21 days ahead, so a training sample from late 2021
  would "know" January 2022 prices. Samples whose label crosses into the next period are
  dropped (799 samples).
- **Same cut as the fund.** The test period starts in January 2024, like the fund's
  backtest (`--teste-desde 2024-01-02`), so the fund's out-of-sample check stays honest.
- **Checked by tests** ([`tests/test_pipeline.py`](tests/test_pipeline.py)): scrambling
  every price after a date must not change any feature before it; the label must not use
  day t; splits must not overlap; and the split adjustment and the crash detector are
  tested on toy cases.

### Step 6. Models

**Baselines** ([`batecdi/baselines.py`](batecdi/baselines.py)): what deep learning has to beat.

| Model | Inputs | Fitting |
|---|---|---|
| Momentum 12-1, last-month reversal, low volatility | one feature each | none: the feature is the score |
| Logistic regression | 16 features | L2 penalty, C chosen on validation (0.01) |
| Gradient boosting | 16 features | depth 2, 100 samples per leaf, 225 trees, chosen on validation |

**Neural networks** ([`batecdi/deep.py`](batecdi/deep.py), PyTorch):

| Model | Inputs | Architecture |
|---|---|---|
| MLP | 16 features | 64 and 32 units, batch norm, ReLU, dropout 0.3 |
| LSTM | 60-day sequences | 1 layer of 32 units, dropout 0.3, linear output on the last step |
| 1D CNN | 60-day sequences | convolutions of 16 and 32 filters (width 5), batch norm, max pooling, global average pooling |
| Hybrid | both | LSTM summary of the sequence joined to the 16 features, then 32 units |

How the LSTM sees one sample, next to the article's:

```mermaid
flowchart TB
    subgraph article["Article (step 1)"]
        direction LR
        a1["19 prices<br/>of one stock"] --> a2["LSTM<br/>2 layers x 32"] --> a3["tomorrow's<br/>price"]
    end
    subgraph project["Project (step 6)"]
        direction LR
        p1["60 days x 5 series<br/>return, market return,<br/>range, volume, gap"] --> p2["LSTM<br/>1 layer x 32"] --> p3["last hidden<br/>state"] --> p4["dropout 0.3<br/>+ linear"] --> p5["P(beats the median<br/>next month)"]
    end
    article ~~~ project
```

Compared with the article's LSTM (2 layers, 32 units, Adam 0.01, 100 full-batch epochs,
no regularisation), the networks here are trained the way Session 18 recommends:
binary cross-entropy, AdamW with learning rate 0.001 and weight decay 0.001, mini-batches
of 256, gradient clipping, dropout, and **early stopping** on the validation loss
(at most 40 epochs, patience 6). Each network is trained with **5 seeds** and the score is
the average of the five, because with a signal this weak a single lucky seed proves
nothing.

### Step 7. How models are judged

The task is to rank the stocks on each date, so every metric is computed per date and
then averaged ([`batecdi/evaluate.py`](batecdi/evaluate.py)):

- **AUC**: chance that a stock that beat the median got a higher score than one that
  didn't (0.50 = coin flip).
- **IC** (information coefficient): rank correlation between the score and the actual
  return. Its t-statistic uses dates 25 trading days apart, so labels don't overlap.
- **Precision of the 10 picks**: share of the top 10 scores that did beat the median.
- **Top-10 excess return**: return of the top 10 minus the average of the 100, per month.
- **Strategy simulation**: every 20 trading days, buy the 10 best scores in equal weights
  at the next open, pay 0.12% per side in costs (B3 fees plus slippage, as in the fund),
  and compare with the CDI, BOVA11 and the 100 stocks in equal weights. A variant holds
  CDI whenever BOVA11 is below its 200-day average (trend filter).

### Step 8. First results, and what they taught

**Run 1: four years of history, "top third" label.** The first version used the files
the fund had (2017-2026, so training on 2018-2021) and asked "will the stock end in the
top third of the 100?". Every model was at chance on validation: AUC between 0.498 and
0.507.

**More history shows the patterns.** With the 2010-2016 files added, training covers
2011-2021. The classic signals turn out to be stable over that period, except for one
stretch ([`reports/signal_ic_by_year.md`](reports/signal_ic_by_year.md)):

![Rank correlation of momentum and volatility with next month's return, by year](reports/figures/step8_signals_by_year.png)

On B3, winners keep winning (12-1 momentum was positive in 10 of 11 training years, mean
+0.071) and calm stocks beat volatile ones, except in 2016-2019, when volatile, high-beta
stocks won. Run 1 trained on 2018-2021, half of it inside that
exception.

**Run 2: eleven years, same "top third" label: still at chance.** AUC between 0.489
and 0.511, and the fitted models had a *negative* rank correlation with returns
([`reports/ablation_top_third/`](reports/ablation_top_third/results_val.md)). The logistic
regression explained why: its largest weight was on idiosyncratic volatility (+0.30), with
the best day of the month also among the top five. A volatile stock is more likely to end
in the top third, and also in the bottom third. In the training years, the most volatile
fifth of stocks ended in the top third 36.8% of the time against 31.4% for the calmest
fifth, and in the bottom third 41.7% against 26.8%:

![Share of each label by volatility quintile](reports/figures/step8_label_vs_volatility.png)

The label rewarded volatility, not expected return, and in 2022 volatile stocks crashed.

**Run 3: eleven years, "beat the median" label.** Being above the median doesn't reward
volatility, because a volatile stock is as likely to be below it. With this one change,
the same logistic regression went from -0.073 to +0.073 in rank correlation, and its
weights became the expected ones: momentum is now the largest (+0.26), and short-term
volatility and range turned negative. Every other model flipped the same way:

![Rank correlation of each model under the two labels](reports/figures/step8_label_ablation.png)

The lesson: **the label design mattered more than the model.** (Run 1 changed both the
history and the label, so the effect of history alone was not measured.)

### Step 9. Current results (validation, 2022-2023)

[`reports/results_val.md`](reports/results_val.md) has the full tables.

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

Networks: average of 5 seeds; validation AUC varies by at most 0.008 between seeds.

![Validation AUC of every model, with one dot per seed for the networks](reports/figures/step9_auc.png)

- **The sequence models are the best fitted models.** The LSTM and CNN, which read the raw
  60 days like the article's LSTM read raw prices, beat every model built on the
  hand-made features, and are the only fitted models still above chance in 2023 (LSTM
  0.522, CNN 0.512; the feature-based ones fall to 0.49).
- **But they mostly rediscovered low volatility.** The LSTM's scores have a 0.79 rank
  correlation with the plain low-volatility signal. What is left after removing that part
  is small (rank correlation 0.026, t = 1.8). Adding the hand-built features to the LSTM
  (hybrid) made it worse.
- **Nothing is statistically significant yet.** t-statistics are around 1.5: two years of
  validation cannot separate these models.
- **As a strategy, nothing beat the CDI** (12.9% a year over 2022-2023):

  | Portfolio | Return (% / yr) | Max drawdown | Sharpe vs CDI |
  |---|---:|---:|---:|
  | LSTM, top 10 | 5.1 | -10.8% | -0.41 |
  | Gradient boosting, top 10 | 3.6 | -20.1% | -0.39 |
  | Low volatility, top 10 | -5.2 | -19.7% | -1.26 |
  | All 100 stocks, equal weight | -9.2 | -28.9% | -0.84 |
  | BOVA11 | 7.7 | -16.4% | -0.14 |
  | CDI | 12.9 | 0% | - |

  ![Growth of R$ 1 for each portfolio, 2022-2023](reports/figures/step9_equity.png)

  The LSTM portfolio beat the average stock by 14 points a year but not the index, which
  is weighted toward the largest companies and did far better than the average stock
  (7.7% against -9.2%). The 200-day trend filter helped the three
  unfitted signals and lowered returns for every fitted model.

Validation numbers are optimistic for the fitted models, since their hyperparameters and
early stopping were chosen on the same period. They are for comparing models, not for
claiming performance; the test set is for that.

### Step 10. What is left

1. **Walk-forward retraining.** Refit every year on all data before it, instead of one
   fit on 2011-2021. This gives several validation years instead of two, so differences
   between models can become significant.
2. **A ranking loss** (or a regression on the return rank) instead of classification,
   since the task is ranking.
3. **Make the sequence add something.** Give the networks the low-volatility signal as an
   input and check whether the raw 60 days add anything on top of it.
4. **Exposure rule.** Drop or replace the trend filter.
5. **Test set, once.** When every choice above is made on validation, run
   `python -m batecdi.baselines --final`, `python -m batecdi.deep --final` and
   `python -m batecdi.report --final`, and report those numbers as they come out. Running
   it earlier and then changing the model would turn the test set into a second
   validation set.
6. **The fund.** If the result holds on the test set, the best model goes into the
   student fund's backtester as a strategy.

---

## Run it

Python 3.11+.

```
pip install -r requirements.txt

# data: either download from B3 and Banco Central (50-100 MB per year)...
python -m batecdi.data.download --start 2010
python -m batecdi.data.build
# ...or reuse the files the fund already has
python -m batecdi.data.build --raw-dir path/to/fundoIQF/dados/b3

python -m batecdi.article       # step 1-2: the article's model on PETR4 (about 3 minutes)
python -m batecdi.dataset       # step 4: universe, features, sequences, labels, splits
python -m batecdi.signals       # step 8: signals by year
python -m batecdi.baselines     # step 6: signals, logistic regression, gradient boosting
python -m batecdi.deep          # step 6: MLP, LSTM, CNN, hybrid (5 seeds each, ~15 minutes on CPU)
python -m batecdi.report        # step 9: reports/results_val.md and reports/equity_val.png
python -m batecdi.figures       # every figure of this README, in reports/figures/
python -m pytest tests          # look-ahead, split and adjustment checks
```

Every setting of the experiment (universe size, horizon, split dates, costs) is in
[`batecdi/config.py`](batecdi/config.py).

## Known limitations

- **Dividends are not added back.** Labels use price returns for every stock, so high
  dividend payers look slightly worse than they are. The fund's backtester credits
  dividends properly.
- **Splits are partly inferred** (step 3), and stock dividends below 20% are too small to
  detect. One large jump remains unverified: CESP6 on 2015-04-30 (-20% at the open,
  treated as a corporate action).
- **The CDI series starts in December 2018.** Enough for the strategy simulation
  (2022 onwards), not for simulating earlier years.
- The download script could not be tested from the environment where this was built (no
  access to B3 or Banco Central). The 2010-2016 files were downloaded by hand from B3 and
  read with the same parser, which was checked against the fund's.

## Repository

```
batecdi/
  config.py          every setting of the experiment
  article.py         steps 1-2: the article's model on PETR4, and its diagnosis
  data/cotahist.py   reads B3 files and the CDI
  data/adjust.py     ticker renames, stock splits, unexplained jumps
  data/build.py      builds the clean daily panel
  dataset.py         universe, features, sequences, labels, splits
  signals.py         rank correlation of the classic signals, by year
  baselines.py       signals, logistic regression, gradient boosting
  deep.py            MLP, LSTM, CNN, hybrid (PyTorch)
  evaluate.py        ranking metrics and strategy simulation
  report.py          validation (or test) report
  figures.py         the figures of this README
data/                small versioned inputs; raw and processed data are not versioned
docs/pitch_pt.md     the project pitch, in Portuguese
reports/             results, figures and the data-event log
tests/               pipeline checks
```
