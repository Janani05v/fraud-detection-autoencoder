# Fraud Detection Using Autoencoders

Unsupervised fraud detection on credit card transactions. An autoencoder learns what
**normal** transactions look like; transactions it cannot rebuild well are flagged.
Fraud labels are **never used to fit** any model or threshold; they are used only to keep
fraud out of the training data and to score the test set.

Compared against **Isolation Forest** and **One-Class SVM**. A Streamlit dashboard lists the
flagged transactions and shows which features caused each flag.

## Results

Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(mlg-ulb), after removing duplicates: 473 fraud cases in the test set. Threshold = 99.5th
percentile of scores on normal validation data.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Fraud caught | False alarms |
|---|---|---|---|---|---|---|---|
| Autoencoder | 0.521 | 0.571 | 0.545 | 0.536 | 0.921 | 270 / 473 | 248 |
| Isolation Forest | 0.414 | 0.404 | 0.409 | 0.387 | 0.953 | 191 / 473 | 270 |
| One-Class SVM | 0.562 | 0.770 | 0.649 | 0.580 | 0.949 | 364 / 473 | 284 |

![Model comparison](docs/model_comparison.png)
![Threshold trade-off](docs/threshold_tradeoff.png)

**Honest notes**
- The One-Class SVM scored best here. The autoencoder is the main model because its error
  splits by feature, which gives a reason for every flag.
- The first run used the 99.9th percentile; it was changed to 99.5 **after seeing test
  results**, so these figures are somewhat optimistic.
- The test set holds all fraud but only 20% of normal rows, so live precision would be lower.
- Results come from a single random seed.

The full write-up is in [`docs/Fraud_Detection_Report.pdf`](docs/Fraud_Detection_Report.pdf).

## Method

| Step | Detail |
|---|---|
| Preprocessing | remove duplicates; drop `Time`; log-transform `Amount`; standardise (training stats only) |
| Split | 60% normal = train, 20% normal = validation, 20% normal + all fraud = test |
| Autoencoder | 29-20-10-20-29, ReLU, MSE, Adam, early stopping on normal validation loss |
| Score | mean squared reconstruction error |
| Threshold | percentile of validation scores (`--quantile`, default 0.995) |
| Baselines | Isolation Forest (200 trees); One-Class SVM (RBF, nu=0.01, 10k-row subsample) |

## Run it

```bash
pip install -r requirements.txt
```
1. Download `creditcard.csv` from Kaggle into `data/`
2. `python train.py` (writes models and reports to `artifacts/`)
3. `streamlit run app.py`

No dataset yet? `python make_sample.py && python train.py --data data/sample.csv` checks that
the code runs. That data is synthetic, so ignore its numbers.

## Files

| File | Purpose |
|---|---|
| `train.py` | split, training, baselines, evaluation, threshold sweep |
| `app.py` | Streamlit dashboard (overview, investigate, model comparison) |
| `make_sample.py` | synthetic data for a quick code check only |
| `docs/` | report PDF and figures |

## Limitations
Two days of data only; random (not time-based) split; fraud resembling normal spending is
missed; V1-V28 are anonymised, so explanations name features but not business meaning.
