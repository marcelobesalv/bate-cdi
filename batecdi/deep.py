"""Step 4: the deep learning models (PyTorch).

    python -m batecdi.deep                    # all four models, 5 seeds each
    python -m batecdi.deep --models lstm cnn --seeds 0 1

  mlp      feed-forward net on the 16 hand-built features (same inputs as the baselines)
  lstm     LSTM on the raw 60-day sequences: does it learn what the features miss?
  cnn      1D convolutions on the same sequences
  hybrid   LSTM on the sequences + the 16 features, joined before the output layer

Regularisation (Session 18): dropout, weight decay, batch norm and early stopping on the
validation loss. Every model is trained with several seeds; the score is the average of
the seeds (a small ensemble), and the spread between seeds is reported, because with a
signal this weak one lucky seed proves nothing.

The test set stays locked unless you pass --final (last run of the project only).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn

from . import config, dataset, report
from .evaluate import ranking_metrics

N_FEATURES, N_CHANNELS = len(dataset.FEATURES), len(dataset.CHANNELS)


class MLP(nn.Module):
    def __init__(self, hidden=(64, 32), dropout=0.3):
        super().__init__()
        layers, width = [], N_FEATURES
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, tab, seq):
        return self.net(tab).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, hidden=32, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(N_CHANNELS, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def encode(self, seq):
        _, (h, _) = self.lstm(seq)                 # hidden state after the last day
        return h[-1]

    def forward(self, tab, seq):
        return self.head(self.encode(seq)).squeeze(-1)


class CNNNet(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 16, kernel_size=5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, tab, seq):
        return self.head(self.conv(seq.transpose(1, 2)).squeeze(-1)).squeeze(-1)


class Hybrid(nn.Module):
    def __init__(self, hidden=32, dropout=0.3):
        super().__init__()
        self.encoder = LSTMNet(hidden, dropout)
        self.head = nn.Sequential(nn.Linear(hidden + N_FEATURES, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, tab, seq):
        return self.head(torch.cat([self.encoder.encode(seq), tab], dim=1)).squeeze(-1)


MODELS = {"mlp": MLP, "lstm": LSTMNet, "cnn": CNNNet, "hybrid": Hybrid}


def predict(model: nn.Module, tab: torch.Tensor, seq: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = [torch.sigmoid(model(tab[i:i + 2048], seq[i:i + 2048])) for i in range(0, len(tab), 2048)]
    return torch.cat(out).numpy()


def train_one(name: str, seed: int, train, val, max_epochs=40, patience=6, lr=1e-3,
              weight_decay=1e-3, batch_size=256) -> nn.Module:
    """Adam + binary cross-entropy; keeps the weights of the epoch with the best validation loss."""
    torch.manual_seed(seed)
    (tab_tr, seq_tr, y_tr), (tab_va, seq_va, y_va) = train, val
    model = MODELS[name]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        order = torch.randperm(len(y_tr), generator=generator)
        for i in range(0, len(order) - 1, batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:                       # batch norm needs at least two samples
                continue
            optimizer.zero_grad()
            loss_fn(model(tab_tr[idx], seq_tr[idx]), y_tr[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(tab_va, seq_va), y_va).item()
        if val_loss < best_loss - 1e-5:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model


def tensors(split: str):
    samples, tab, seq = dataset.load(split)
    return samples, (torch.from_numpy(tab), torch.from_numpy(seq),
                     torch.from_numpy(samples["y"].to_numpy(np.float32)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--final", action="store_true", help="also score the locked test set")
    args = ap.parse_args()

    _, train = tensors("train")
    s_val, val = tensors("val")
    splits = {"val": (s_val, val)}
    if args.final:
        splits["test"] = tensors("test")
    models_dir = config.ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    seeds_path = config.REPORTS_DIR / "deep_seeds_val.json"
    spread = json.loads(seeds_path.read_text()) if seeds_path.exists() else {}

    for name in args.models:
        per_seed = {split: [] for split in splits}
        for seed in args.seeds:
            model = train_one(name, seed, train, val)
            torch.save(model.state_dict(), models_dir / f"{name}_seed{seed}.pt")
            for split, (_, (tab, seq, _)) in splits.items():
                per_seed[split].append(predict(model, tab, seq))
        aucs = [ranking_metrics(s_val, p)["auc"] for p in per_seed["val"]]
        spread[name] = {"seeds": args.seeds, "val_auc_per_seed": [round(a, 4) for a in aucs]}
        for split, (samples, _) in splits.items():
            report.save_scores(split, samples, {name: np.mean(per_seed[split], axis=0)})
        ensemble = ranking_metrics(s_val, np.mean(per_seed["val"], axis=0))["auc"]
        print(f"{name}: validation AUC per seed {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}, "
              f"ensemble of {len(aucs)} seeds {ensemble:.3f}")
    seeds_path.write_text(json.dumps(spread, indent=2))


if __name__ == "__main__":
    main()
