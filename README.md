# Customer Churn Prediction

## Train and evaluate

Create/activate an environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the end-to-end pipeline from the repository root:

```powershell
python train_model.py
```

By default, the script trains with `dataset/churn-bigml-80.csv` and evaluates
once on `dataset/churn-bigml-20.csv`. It follows the notebook's selected
XGBoost setup, including its engineered features and removal of redundant
charge/location columns. It imputes missing data, scales numeric features, and
one-hot encodes categorical features. Stratified cross-validation measures
ROC-AUC on the training data; the separate holdout is used for final evaluation.

Override the dataset locations, target, cross-validation folds, or output folder:

```powershell
python train_model.py `
  --train-data dataset/churn-bigml-80.csv `
  --test-data dataset/churn-bigml-20.csv `
  --target Churn `
  --cv-folds 5 `
  --random-state 42 `
  --output-dir artifacts
```

The output folder contains:

- `churn_pipeline.joblib`: fitted preprocessing and model pipeline. Load it with
  `joblib.load(...)` and pass a DataFrame of customer features to
  `predict()` or `predict_proba()`. Keep `pipeline_preprocessing.py` alongside
  the artifact so its serialized feature-preparation step is importable.
- `metrics.json`: selected model, cross-validation scores, holdout metrics,
  confusion matrix, and classification report.
- `model_comparison.csv`: cross-validation ROC-AUC summary for the selected model.
- `test_predictions.csv`: holdout labels, predictions, and churn probabilities.

## Run the Streamlit demo

Install the dependencies, train the model if the artifact is missing, then start
the app from the repository root:

```powershell
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The app lets you select one of the 667 records in the supplied test set, see the
XGBoost churn prediction and probability, and reveal the known outcome separately.
It scores only records from this dataset; it is a demonstration, not a validated
tool for other telecom companies or live customer decisions.
