"""Streamlit demo for exploring churn predictions on the held-out test records."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pipeline_preprocessing import normalize_column_name


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "churn_pipeline.joblib"
TEST_DATA_PATH = PROJECT_ROOT / "dataset" / "churn-bigml-20.csv"


def format_churn_label(value: object) -> str:
    """Format a supported churn label for display."""
    normalized = str(value).strip().casefold()
    if normalized in {"1", "true", "yes"}:
        return "Churn"
    if normalized in {"0", "false", "no"}:
        return "No churn"
    return f"Unknown ({value})"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_data() -> pd.DataFrame:
    return pd.read_csv(TEST_DATA_PATH)


st.set_page_config(
    page_title="Telecom Churn Explorer",
    page_icon="📊",
    layout="wide",
)

st.title("Telecom Customer Churn Explorer")
st.write(
    "Choose a record from the supplied test set and explore the model's churn "
    "prediction."
)
st.info(
    "Demo only: this model was trained on one telecom dataset and is not "
    "validated for other companies or live customer decisions."
)

missing_files = [
    path for path in (MODEL_PATH, TEST_DATA_PATH) if not path.is_file()
]
if missing_files:
    missing_list = "\n".join(f"- `{path.relative_to(PROJECT_ROOT)}`" for path in missing_files)
    st.error(
        "Required project files are missing:\n"
        f"{missing_list}\n\n"
        "From the project folder, run `python train_model.py` to create the "
        "model artifact and ensure the test CSV is present."
    )
    st.stop()

model = load_model()
test_data = load_test_data()

if test_data.empty:
    st.error(f"The test dataset is empty: `{TEST_DATA_PATH.name}`.")
    st.stop()

target_column = next(
    (
        column
        for column in test_data.columns
        if normalize_column_name(column) == "churn"
    ),
    None,
)
if target_column is None:
    st.error("The test dataset does not contain the expected Churn target column.")
    st.stop()

if 1 not in model.classes_:
    st.error("The loaded model does not contain the expected churn class (1).")
    st.stop()

st.sidebar.header("About this demo")
st.sidebar.write(f"Test-set records: **{len(test_data):,}**")
st.sidebar.write(
    "Each record is scored without its known Churn label. "
    "The label is available below the prediction for comparison."
)
st.sidebar.caption(
    "The provided test set has already been used during notebook experimentation, "
    "so these results are illustrative rather than an untouched final evaluation."
)

record_number = st.selectbox(
    "Choose a test-set customer",
    options=range(1, len(test_data) + 1),
    format_func=lambda number: f"Test record #{number:03}",
)
selected_record = test_data.iloc[[record_number - 1]]
selected_features = selected_record.drop(columns=[target_column]).copy()
selected_features.columns = [
    normalize_column_name(column) for column in selected_features.columns
]

expected_features = list(model.feature_names_in_)
if set(selected_features.columns) != set(expected_features):
    missing = sorted(set(expected_features) - set(selected_features.columns))
    unexpected = sorted(set(selected_features.columns) - set(expected_features))
    st.error(
        "The selected dataset does not match the model's expected feature schema. "
        f"Missing: {missing}; unexpected: {unexpected}."
    )
    st.stop()
selected_features = selected_features[expected_features]

predicted_churn = int(model.predict(selected_features)[0])
churn_probability = float(
    model.predict_proba(selected_features)[0, list(model.classes_).index(1)]
)

if predicted_churn == 1:
    st.warning("### Model prediction: likely to churn")
else:
    st.success("### Model prediction: unlikely to churn")

st.metric("Estimated churn probability", f"{churn_probability:.1%}")
st.progress(churn_probability, text="Churn probability")
st.caption(
    "The binary prediction uses the model's default 50% probability threshold. "
    "A probability is an estimate, not a guarantee."
)

record_values = selected_record.iloc[0]
normalized_values = {
    normalize_column_name(column): value
    for column, value in record_values.items()
}
account_length, international_plan, service_calls, day_minutes = st.columns(4)
account_length.metric(
    "Account length", f"{normalized_values.get('account_length', 'N/A')}"
)
international_plan.metric(
    "International plan",
    f"{normalized_values.get('international_plan', 'N/A')}",
)
service_calls.metric(
    "Customer service calls",
    f"{normalized_values.get('customer_service_calls', 'N/A')}",
)
day_minutes.metric(
    "Day minutes", f"{normalized_values.get('total_day_minutes', 'N/A')}"
)

with st.expander("View customer record details"):
    record_details = (
        selected_record.drop(columns=[target_column])
        .iloc[0]
        .rename_axis("Feature")
        .reset_index(name="Value")
    )
    record_details["Value"] = record_details["Value"].map(str)
    st.dataframe(record_details, hide_index=True, width="stretch")

with st.expander("Reveal known test-set outcome"):
    actual_churn = format_churn_label(selected_record[target_column].iloc[0])
    st.write(f"Known outcome for this test record: **{actual_churn}**")
    st.caption("This actual outcome is shown only for comparison; it is not model input.")
