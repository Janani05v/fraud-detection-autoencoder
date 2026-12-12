"""Train on normal transactions only; labels are used to split and to score, never to fit."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from torch import nn

SEED = 42


def features(df):
    """Time is dropped (offset from first row, not a clock time); Amount is log-scaled."""
    x = df.drop(columns=["Time", "Class"], errors="ignore").copy()
    x["Amount"] = np.log1p(x["Amount"])
    return x


class AutoEncoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 20), nn.ReLU(), nn.Linear(20, 10), nn.ReLU(),
            nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, n))

    def forward(self, x):
        return self.net(x)


def sq_errors(model, x):
    """Per-feature squared reconstruction error."""
    model.eval()
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32)
        return ((model(t) - t) ** 2).numpy()


def fit_autoencoder(x_train, x_val, epochs, patience=5):
    model = AutoEncoder(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    data = torch.tensor(x_train, dtype=torch.float32)
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(data)).split(256):
            loss = nn.functional.mse_loss(model(data[batch]), data[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(sq_errors(model, x_val).mean())
        print(f"epoch {epoch + 1:3d}  val_mse {val:.5f}")
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


def evaluate(name, y, score, threshold):
    pred = score > threshold
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"model": name, "precision": p, "recall": r, "f1": f1,
            "pr_auc": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
            "fraud_caught": int(tp), "fraud_total": int(tp + fn), "false_alarms": int(fp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--quantile", type=float, default=0.995,
                    help="threshold = this quantile of scores on held-out NORMAL data")
    args = ap.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = pd.read_csv(args.data).drop_duplicates().reset_index(drop=True)
    normal, fraud = df[df.Class == 0], df[df.Class == 1]
    # 60% train, 20% validation (threshold), 20% test; all fraud goes to test
    train, rest = train_test_split(normal, train_size=0.6, random_state=SEED)
    val, test_normal = train_test_split(rest, test_size=0.5, random_state=SEED)
    test = pd.concat([test_normal, fraud])
    y = test.Class.to_numpy()

    scaler = StandardScaler().fit(features(train))
    x_train, x_val, x_test = (scaler.transform(features(d)) for d in (train, val, test))

    model = fit_autoencoder(x_train, x_val, args.epochs)
    val_score = sq_errors(model, x_val).mean(axis=1)
    errors = sq_errors(model, x_test)
    score = errors.mean(axis=1)
    threshold = float(np.quantile(val_score, args.quantile))
    results = [evaluate("Autoencoder", y, score, threshold)]

    iso = IsolationForest(n_estimators=200, random_state=SEED).fit(x_train)
    # One-Class SVM scales badly with rows, so it is fitted on a 10k subsample
    sub = np.random.choice(len(x_train), min(10000, len(x_train)), replace=False)
    svm = OneClassSVM(nu=0.01, gamma="scale").fit(x_train[sub])
    for name, m in [("Isolation Forest", iso), ("One-Class SVM", svm)]:
        t = np.quantile(-m.score_samples(x_val), args.quantile)
        results.append(evaluate(name, y, -m.score_samples(x_test), t))

    table = pd.DataFrame(results)
    sweep = pd.DataFrame([
        {"quantile": q, "threshold": float(np.quantile(val_score, q)),
         **evaluate("Autoencoder", y, score, np.quantile(val_score, q))}
        for q in (0.99, 0.995, 0.999, 0.9995, 0.9999)]).drop(columns="model")
    table.to_csv(out / "model_comparison.csv", index=False)
    sweep.to_csv(out / "threshold_tradeoff.csv", index=False)

    # per-feature error relative to what is typical for that feature on normal data
    typical = sq_errors(model, x_val).mean(axis=0)
    scored = test.copy()
    scored["score"] = score
    pd.concat([scored.reset_index(drop=True),
               pd.DataFrame(errors, columns=[f"err_{c}" for c in features(test).columns])],
              axis=1).to_csv(out / "scored_test.csv", index=False)
    torch.save(model.state_dict(), out / "autoencoder.pt")
    joblib.dump(scaler, out / "scaler.joblib")
    (out / "meta.json").write_text(json.dumps({
        "data": args.data, "threshold": threshold, "quantile": args.quantile,
        "features": list(features(test).columns), "typical_error": typical.tolist(),
        "mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist()}, indent=2))
    print("\n", table.round(3).to_string(index=False))
    print("\nThreshold trade-off\n", sweep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
