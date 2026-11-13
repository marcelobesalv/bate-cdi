"""Step 1 of the project: the starting point suggested by the professor.

    python -m batecdi.article

Replicates "Stock Price Prediction with PyTorch" (Rodolfo Saldanha, The Startup / Medium,
June 2020) on one B3 stock, then checks what the model really learned (step 2 of the
README). Outputs go to reports/step1_article/.

The article, exactly as published (Amazon close price there, PETR4 here):
  * one stock, one series: the daily close price
  * MinMaxScaler(feature_range=(-1, 1)) fitted on the WHOLE series, before the split
  * windows of 20 days: the first 19 are the input, the 20th is the target
  * last 20% of the windows for test, in time order
  * LSTM and GRU: input 1, hidden 32, 2 layers, linear output on the last step
  * MSE loss, Adam with lr = 0.01, 100 epochs, full batch (one step per epoch)

Only data up to config.VAL_END (2023) is used: 2024 onwards is the project's locked test
period, and nothing in the project looks at it before the end.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn

from . import config

TICKER = "PETR4"
LOOKBACK = 20
HIDDEN, LAYERS, LR, EPOCHS = 32, 2, 0.01, 100
SEEDS = [0, 1, 2]
OUT = config.REPORTS_DIR / "step1_article"


class Recurrent(nn.Module):
    """The article's LSTM / GRU: recurrent layers, then a linear layer on the last step."""

    def __init__(self, cell: str):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(1, HIDDEN, LAYERS, batch_first=True)
        self.fc = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        out, _ = self.rnn(x)            # zero initial states, as in the article
        return self.fc(out[:, -1, :])


def windows(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Article's sliding windows: x = 19 values, y = the 20th."""
    data = np.stack([series[i:i + LOOKBACK] for i in range(len(series) - LOOKBACK)])
    return data[:, :-1, None], data[:, -1, None]


def train(cell: str, seed: int, x: np.ndarray, y: np.ndarray) -> tuple[nn.Module, list[float]]:
    torch.manual_seed(seed)
    model = Recurrent(cell)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss(reduction="mean")
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    history = []
    for _ in range(EPOCHS):                     # full batch, one optimizer step per epoch
        optimizer.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return model, history


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).numpy()


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def direction_accuracy(pred, actual, yesterday) -> float:
    """Share of days where the model got the sign of the move right."""
    return float(np.mean(np.sign(pred - yesterday) == np.sign(actual - yesterday)))


def price_experiment(prices: pd.Series, fit_scaler_on_train: bool) -> dict:
    """The article's setup. With fit_scaler_on_train=False it is an exact replica."""
    raw = prices.to_numpy()[:, None]
    n_windows = len(raw) - LOOKBACK
    n_test = int(np.round(0.2 * n_windows))
    n_train = n_windows - n_test
    scaler = MinMaxScaler(feature_range=(-1, 1))
    if fit_scaler_on_train:                     # only prices the model may see in training
        scaler.fit(raw[: n_train + LOOKBACK - 1])
    else:                                       # the article: min and max of the whole series
        scaler.fit(raw)
    x, y = windows(scaler.transform(raw)[:, 0])
    x_tr, y_tr, x_te, y_te = x[:n_train], y[:n_train], x[n_train:], y[n_train:]

    def to_price(v):
        return scaler.inverse_transform(v.reshape(-1, 1))[:, 0]

    actual_tr, actual_te = to_price(y_tr), to_price(y_te)
    yesterday_tr, yesterday_te = to_price(x_tr[:, -1, 0]), to_price(x_te[:, -1, 0])
    dates = prices.index[LOOKBACK:]
    result = {
        "train_period": [str(dates[0].date()), str(dates[n_train - 1].date())],
        "test_period": [str(dates[n_train].date()), str(dates[-1].date())],
        "n_train": int(n_train), "n_test": int(n_test),
        "persistence": {"rmse_train": rmse(yesterday_tr, actual_tr), "rmse_test": rmse(yesterday_te, actual_te)},
        "share_up_days_test": float(np.mean(actual_te > yesterday_te)),
    }
    curves = {"dates": dates[n_train:], "actual": actual_te}
    for cell in ("lstm", "gru"):
        runs = []
        for seed in SEEDS:
            model, history = train(cell, seed, x_tr, y_tr)
            p_tr, p_te = to_price(predict(model, x_tr)), to_price(predict(model, x_te))
            runs.append({
                "rmse_train": rmse(p_tr, actual_tr), "rmse_test": rmse(p_te, actual_te),
                "direction_test": direction_accuracy(p_te, actual_te, yesterday_te),
                # how far the forecast moves away from yesterday's price, vs how far the price moves
                "mean_abs_move_pred": float(np.mean(np.abs(p_te - yesterday_te))),
                "final_train_loss": history[-1], "loss_epoch_40": history[39],
            })
            if seed == SEEDS[0]:
                curves[cell] = p_te
        result[cell] = {k: [r[k] for r in runs] for k in runs[0]}
    result["mean_abs_move_actual"] = float(np.mean(np.abs(actual_te - yesterday_te)))
    return result, curves


def return_experiment(prices: pd.Series) -> dict:
    """Same network and training, but the target is tomorrow's log return (what can be
    traded) and the scaler is fitted on the training part only."""
    r = np.log(prices).diff().dropna().to_numpy()
    n_windows = len(r) - LOOKBACK
    n_test = int(np.round(0.2 * n_windows))
    n_train = n_windows - n_test
    scaler = StandardScaler().fit(r[: n_train + LOOKBACK - 1, None])
    x, y = windows(scaler.transform(r[:, None])[:, 0])
    x_tr, y_tr, x_te, y_te = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
    actual = scaler.inverse_transform(y_te)[:, 0]
    out = {"zero_forecast_rmse": rmse(0.0, actual), "share_up_days_test": float(np.mean(actual > 0))}
    for cell in ("lstm", "gru"):
        runs = []
        for seed in SEEDS:
            model, _ = train(cell, seed, x_tr, y_tr)
            pred = scaler.inverse_transform(predict(model, x_te))[:, 0]
            runs.append({"rmse": rmse(pred, actual),
                         "direction": float(np.mean(np.sign(pred) == np.sign(actual))),
                         "corr": float(np.corrcoef(pred, actual)[0, 1])})
        out[cell] = {k: [run[k] for run in runs] for k in runs[0]}
    return out


def plot(curves: dict, path, last_days: int | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sl = slice(-last_days, None) if last_days else slice(None)
    dates = curves["dates"][sl]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(dates, curves["actual"][sl], color="#0b0b0b", linewidth=2, label="Actual close")
    ax.plot(dates, curves["lstm"][sl], color="#2a78d6", linewidth=2, label="LSTM forecast")
    ax.plot(dates, curves["gru"][sl], color="#eb6834", linewidth=2, label="GRU forecast")
    ax.set_ylabel("PETR4, R$ (split-adjusted)", color="#52514e")
    ax.tick_params(colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9c8c3")
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9)
    title = f"Last {last_days} test days: the forecasts trail the price by about a day" if last_days else \
        "Test period: forecasts look almost perfect"
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def summarize(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(config.PROCESSED_DIR / "panel.parquet", columns=["ticker", "date", "adj_close"])
    prices = panel[panel["ticker"] == TICKER].set_index("date")["adj_close"]
    prices = prices[prices.index <= pd.Timestamp(config.VAL_END)]

    replica, curves = price_experiment(prices, fit_scaler_on_train=False)
    fixed_scaler, _ = price_experiment(prices, fit_scaler_on_train=True)
    returns = return_experiment(prices)
    plot(curves, OUT / "prices_test.png")
    plot(curves, OUT / "prices_test_last60.png", last_days=60)
    (OUT / "results.json").write_text(json.dumps(
        {"replica": replica, "scaler_fitted_on_train": fixed_scaler, "returns": returns}, indent=2))

    rows = []
    for name, res in (("Replica (scaler on all data)", replica), ("Scaler fitted on train only", fixed_scaler)):
        for cell in ("lstm", "gru"):
            rows.append({"setup": name, "model": cell.upper(),
                         "RMSE train (R$)": summarize(res[cell]["rmse_train"]),
                         "RMSE test (R$)": summarize(res[cell]["rmse_test"]),
                         "Direction right, test": summarize(res[cell]["direction_test"])})
        rows.append({"setup": name, "model": "Persistence (tomorrow = today)",
                     "RMSE train (R$)": f"{res['persistence']['rmse_train']:.3f}",
                     "RMSE test (R$)": f"{res['persistence']['rmse_test']:.3f}",
                     "Direction right, test": "-"})
    ret_rows = [{"model": cell.upper(), "RMSE": summarize(returns[cell]["rmse"]),
                 "Direction right": summarize(returns[cell]["direction"]),
                 "Correlation with actual": summarize(returns[cell]["corr"])} for cell in ("lstm", "gru")]
    ret_rows.append({"model": "Zero (no change)", "RMSE": f"{returns['zero_forecast_rmse']:.4f}",
                     "Direction right": "-", "Correlation with actual": "-"})
    text = (f"# Step 1: the article's model on {TICKER}\n\n"
            f"Train {replica['train_period'][0]} to {replica['train_period'][1]} ({replica['n_train']} windows), "
            f"test {replica['test_period'][0]} to {replica['test_period'][1]} ({replica['n_test']} windows). "
            f"Seeds {SEEDS}: mean ± standard deviation.\n\n"
            f"## Predicting the price\n\n{pd.DataFrame(rows).to_markdown(index=False)}\n\n"
            f"Average daily move of the forecast away from yesterday's price (LSTM, test): "
            f"R$ {np.mean(replica['lstm']['mean_abs_move_pred']):.3f}; of the actual price: "
            f"R$ {replica['mean_abs_move_actual']:.3f}. Share of up days in the test period: "
            f"{replica['share_up_days_test']:.1%}.\n\n"
            f"## Predicting tomorrow's return instead\n\n{pd.DataFrame(ret_rows).to_markdown(index=False)}\n\n"
            f"Share of up days in the test period: {returns['share_up_days_test']:.1%}.\n")
    (OUT / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
