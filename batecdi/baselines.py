"""Step 3: the models deep learning has to beat.

    python -m batecdi.baselines

  momentum_12_1, reversal_1m, low_vol   one hand-built signal each, no fitting at all
  logistic                              L2 logistic regression on the 16 features
  boosting                              gradient-boosted trees on the 16 features

Hyperparameters are chosen on the validation set. The test set stays locked: nothing here
reads it unless you pass --final, which is for the last run of the project only.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import dataset, report
from .evaluate import ranking_metrics


def single_signals(x: np.ndarray) -> dict[str, np.ndarray]:
    col = dataset.FEATURES.index
    return {"momentum_12_1": x[:, col("mom_252_21")],
            "reversal_1m": -x[:, col("mom_21")],
            "low_vol": -x[:, col("vol_63")]}


def fit_logistic(train, val):
    (s_tr, x_tr), (s_va, x_va) = train, val
    best = None
    for c in (0.001, 0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=1000).fit(x_tr, s_tr["y"])
        auc = ranking_metrics(s_va, model.predict_proba(x_va)[:, 1])["auc"]
        if best is None or auc > best[0]:
            best = (auc, c, model)
    print(f"logistic: C = {best[1]}")
    return best[2]


def fit_boosting(train, val):
    (s_tr, x_tr), (s_va, x_va) = train, val
    best = None
    for depth in (2, 3):
        for leaf in (100, 400):
            model = HistGradientBoostingClassifier(
                learning_rate=0.03, max_depth=depth, min_samples_leaf=leaf, max_iter=300,
                l2_regularization=1.0, early_stopping=False, random_state=0).fit(x_tr, s_tr["y"])
            for i, proba in enumerate(model.staged_predict_proba(x_va), start=1):
                if i % 25:
                    continue
                auc = ranking_metrics(s_va, proba[:, 1])["auc"]
                if best is None or auc > best[0]:
                    best = (auc, depth, leaf, i)
    _, depth, leaf, n_iter = best
    print(f"boosting: max_depth = {depth}, min_samples_leaf = {leaf}, trees = {n_iter}")
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_depth=depth, min_samples_leaf=leaf, max_iter=n_iter,
        l2_regularization=1.0, early_stopping=False, random_state=0).fit(x_tr, s_tr["y"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="also score the locked test set")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    s_tr, x_tr, _ = dataset.load("train")
    s_va, x_va, _ = dataset.load("val")
    logistic = fit_logistic((s_tr, x_tr), (s_va, x_va))
    boosting = fit_boosting((s_tr, x_tr), (s_va, x_va))

    for split in ["val"] + (["test"] if args.final else []):
        samples, x, _ = dataset.load(split)
        scores = single_signals(x)
        scores["logistic"] = logistic.predict_proba(x)[:, 1]
        scores["boosting"] = boosting.predict_proba(x)[:, 1]
        report.save_scores(split, samples, scores)
    coef = dict(zip(dataset.FEATURES, logistic.coef_[0].round(2)))
    print("logistic coefficients:", dict(sorted(coef.items(), key=lambda kv: -abs(kv[1]))))


if __name__ == "__main__":
    main()
