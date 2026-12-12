"""Synthetic stand-in with the Kaggle schema. ONLY for checking that the code runs.
Never report metrics from this data."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n, n_fraud = 20000, 60
latent = rng.normal(size=(n, 6))
V = latent @ rng.normal(size=(6, 28)) + 0.3 * rng.normal(size=(n, 28))
y = np.zeros(n, dtype=int)
idx = rng.choice(n, n_fraud, replace=False)
y[idx] = 1
V[np.ix_(idx, range(8))] += rng.normal(0, 5, size=(n_fraud, 8))
df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
df["Amount"] = rng.lognormal(3, 1.4, n).round(2)
df["Class"] = y
Path("data").mkdir(exist_ok=True)
df.to_csv("data/sample.csv", index=False)
print("wrote data/sample.csv")
