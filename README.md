# Bank campaign

A term-deposit campaign from a Portuguese retail bank. The raw file has 45,211 contacts, 5,289
completed deposits, and a duration field that is only known after the call. The app separates the
deployable pre-call question from the post-call benchmark and puts the campaign economics next to
the probability.

## What is here

The original repository had a multi-view exploratory panel and two saved classifiers. Those views
are preserved: numeric and categorical structure, summary statistics, the subscription pie, and the
histogram, Q-Q and box plot trio for each numeric variable. The original logistic regression and
multilayer perceptron remain on disk and can be read from the original-model panel in Benchmarks.

The new study adds:

- The original drop-first one-hot encoding, with 42 post-call columns and 41 pre-call columns.
- A two-view leakage audit. The pre-call view excludes `duration`; the post-call view includes it.
  The headline delta uses a paired regularized logistic model with the same folds and features, so
  only `duration` changes between the two numbers.
- Fold-local outlier handling: winsorization, IQR capping and isolation-forest screening, compared
  after encoding and fitted inside each outer training fold.
- Five models: regularized logistic regression, random forest, GPU-tuned XGBoost, LightGBM and
  CatBoost. Each outer fold selects its own hyperparameters and fits isotonic calibration on the
  training rows only.
- Out-of-fold ROC-AUC, PR-AUC, F1, Brier score, expected calibration error, reliability diagrams,
  cumulative gains, accumulated lift (ALIFT) and a confusion matrix at a chosen threshold.
- Linear SHAP values for the live logistic model, computed exactly in the app for any client input.
- A campaign ROI calculator with call cost, deposit profit, threshold, expected net profit, optimal
  target decile and per-client drivers.

## Method order

1. Raw exploration. No rows are removed and no target-derived column is created.
2. Feature engineering. `pandas.get_dummies(..., drop_first=True)` reproduces the original matrix.
3. Outlier handling. Winsorization is fixed before scoring. Bounds are fitted after engineering and
   inside the outer training fold, and test rows are transformed with the training bounds only. IQR
   capping and the isolation-forest screen are compared by inner training CV inside each outer
   training fold; no outer test row chooses the handling.
4. Model tuning and calibration. The inner loop tunes; isotonic calibration is fitted on outer
   training predictions; the outer test fold is scored once.
5. Decision analysis. The live logistic surface is replayed over thresholds and deciles with the
   campaign's call cost and deposit margin.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The deployed app loads:

```text
artifacts/bank_benchmarks.json
models/feature_schema.json
models/live_pre_call.joblib
models/live_post_call.joblib
models/local_shap_basis.json
```

The Heroku runtime is CPU only. XGBoost, Optuna, LightGBM, CatBoost and the GPU are training-time
dependencies.

## Rebuild the artifacts

```bash
pip install -r requirements-train.txt
python scripts/train_local_artifacts.py
```

`requirements-train.txt` pins a CUDA-enabled PyTorch build plus XGBoost, Optuna, LightGBM and
CatBoost. The script writes the benchmark JSON, the out-of-fold prediction archive used by the
tests, and the two compact live bundles. It records the Python, package, GPU and XGBoost device
details in the artifact.

## Verify

```bash
pytest -q
```

The tests recompute every exported fold metric from `artifacts/oof_predictions.npz` and require a
match below `1e-6`. They also check the dataset hash, the original encoded column order, fold-local
outlier counts, calibration bins, gains, threshold net profit, SHAP additivity, model checksums, the
Heroku stack files and the UI copy contract.

## Stack

- Python 3.12 on Heroku, `heroku-26`
- Streamlit, pandas, NumPy, scikit-learn, SciPy, Altair, joblib
- `Procfile` binds Streamlit to `$PORT`
- No `runtime.txt`; `.python-version` selects 3.12
