# Step 1: the article's model on PETR4

Train 2010-02-02 to 2021-03-25 (2757 windows), test 2021-03-26 to 2023-12-28 (689 windows). Seeds [0, 1, 2]: mean ± standard deviation.

## Predicting the price

| setup                        | model                          | RMSE train (R$)   | RMSE test (R$)   | Direction right, test   |
|:-----------------------------|:-------------------------------|:------------------|:-----------------|:------------------------|
| Replica (scaler on all data) | LSTM                           | 0.733 ± 0.041     | 1.041 ± 0.022    | 0.498 ± 0.003           |
| Replica (scaler on all data) | GRU                            | 0.557 ± 0.003     | 0.793 ± 0.009    | 0.490 ± 0.003           |
| Replica (scaler on all data) | Persistence (tomorrow = today) | 0.536             | 0.744            | -                       |
| Scaler fitted on train only  | LSTM                           | 0.750 ± 0.037     | 1.075 ± 0.048    | 0.499 ± 0.005           |
| Scaler fitted on train only  | GRU                            | 0.560 ± 0.002     | 0.789 ± 0.007    | 0.495 ± 0.004           |
| Scaler fitted on train only  | Persistence (tomorrow = today) | 0.536             | 0.744            | -                       |

Average daily move of the forecast away from yesterday's price (LSTM, test): R$ 0.573; of the actual price: R$ 0.522. Share of up days in the test period: 54.0%.

## Predicting tomorrow's return instead

| model            | RMSE          | Direction right   | Correlation with actual   |
|:-----------------|:--------------|:------------------|:--------------------------|
| LSTM             | 0.030 ± 0.004 | 0.501 ± 0.003     | -0.034 ± 0.011            |
| GRU              | 0.030 ± 0.000 | 0.504 ± 0.013     | 0.024 ± 0.015             |
| Zero (no change) | 0.0251        | -                 | -                         |

Share of up days in the test period: 54.0%.
