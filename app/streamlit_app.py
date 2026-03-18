from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATA_PATH
from src.data_loader import load_dataset, preprocess_dataset
from src.database import read_from_sqlite, write_to_sqlite
from src.eda import infer_data_granularity, plot_seasonality, plot_time_series, plot_yearly_pattern
from src.evaluate import build_metrics_table
from src.features import train_test_split_time_series
from src.models import train_and_compare_models


st.set_page_config(page_title="Demand Forecasting System", layout="wide")
st.title("End-to-End Demand Forecasting System")
st.caption("Upload a dataset and compare ARIMA, Random Forest, and LSTM forecasts.")


MIN_VALID_POINTS = 8


def get_numeric_columns(df: pd.DataFrame, min_valid_points: int = MIN_VALID_POINTS) -> list[str]:
    numeric_cols = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() >= min_valid_points:
            numeric_cols.append(col)
    return numeric_cols


def get_date_columns(df: pd.DataFrame, min_valid_points: int = MIN_VALID_POINTS) -> list[str]:
    date_cols = []
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() >= min_valid_points:
            date_cols.append(col)
    return date_cols


def build_prediction_plot(prediction_df: pd.DataFrame, selected_model: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    model_df = prediction_df[prediction_df["model"] == selected_model].copy()
    if model_df.empty:
        ax.text(0.5, 0.5, "No predictions available for this model.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    ax.plot(model_df["date"], model_df["actual"], label="Actual", linewidth=2, color="#0f172a")
    ax.plot(model_df["date"], model_df["prediction"], label="Prediction", linewidth=2, color="#dc2626")
    ax.set_title(f"{selected_model} Forecast vs Actual")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    ax.legend()
    fig.autofmt_xdate()
    return fig


@st.cache_data(show_spinner=False)
def load_input_data(uploaded_file):
    if uploaded_file is not None:
        return load_dataset(uploaded_file=uploaded_file)
    return load_dataset(file_path=DEFAULT_DATA_PATH)


uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

try:
    raw_df = load_input_data(uploaded_file)
except Exception as exc:
    st.error(f"Could not read file: {exc}")
    st.stop()

if raw_df.empty:
    st.error("The uploaded file is empty.")
    st.stop()

all_columns = list(raw_df.columns)
if not all_columns:
    st.error("No columns were found in the uploaded file.")
    st.stop()

date_columns = get_date_columns(raw_df)
numeric_columns = get_numeric_columns(raw_df)

if not date_columns:
    st.error("No usable date column was found. Please upload a file with at least 8 valid date values in one column.")
    st.write("Available columns:", all_columns)
    st.stop()

if not numeric_columns:
    st.error("No usable numeric target column was found. Please upload a file with at least 8 numeric values in one column.")
    st.write("Available columns:", all_columns)
    st.stop()

date_col = st.sidebar.selectbox("Date column", date_columns, index=0)
target_col = st.sidebar.selectbox("Target column", numeric_columns, index=0)
test_size = st.sidebar.slider("Test horizon", min_value=4, max_value=36, value=12, step=1)
selected_model = st.sidebar.selectbox("Select model", ["ARIMA", "Random Forest", "LSTM"])
run_button = st.sidebar.button("Run Forecasting Pipeline", type="primary")

try:
    clean_df = preprocess_dataset(raw_df, date_col=date_col, target_col=target_col)
except Exception as exc:
    st.error(f"Could not preprocess the selected columns: {exc}")
    st.stop()

st.subheader("Dataset Preview")
col1, col2 = st.columns(2)
with col1:
    st.write("Raw Data")
    st.dataframe(raw_df.head(10), use_container_width=True)
with col2:
    st.write("Preprocessed Data")
    st.dataframe(clean_df.head(10), use_container_width=True)

st.subheader("Exploratory Data Analysis")
eda_col1, eda_col2, eda_col3 = st.columns(3)
with eda_col1:
    st.pyplot(plot_time_series(clean_df))
with eda_col2:
    st.pyplot(plot_seasonality(clean_df))
with eda_col3:
    st.pyplot(plot_yearly_pattern(clean_df))

st.write(f"Detected data granularity: `{infer_data_granularity(clean_df)}`")
st.write(f"Rows after preprocessing: `{len(clean_df)}`")

if uploaded_file is not None:
    st.info(
        "Only columns with enough valid date or numeric values are shown in the sidebar. "
        "Text columns such as URLs or descriptions are excluded from forecasting targets."
    )

if run_button:
    try:
        min_required_rows = max(test_size + 8, 20)
        if len(clean_df) < min_required_rows:
            st.warning(
                f"Not enough rows for forecasting. Need at least {min_required_rows} rows, found {len(clean_df)}."
            )
            st.stop()

        if len(clean_df) <= test_size:
            st.warning("Test horizon must be smaller than the number of available rows.")
            st.stop()

        db_path = PROJECT_ROOT / "data" / "streamlit_temp.db"
        write_to_sqlite(clean_df, db_path=db_path)
        sql_df = read_from_sqlite(db_path=db_path)
        train_df, test_df = train_test_split_time_series(sql_df, test_size=test_size)

        results = train_and_compare_models(train_df=train_df, test_df=test_df)
        metrics_df = build_metrics_table(results)

        predictions = []
        for model_name, result in results.items():
            predictions.append(
                pd.DataFrame(
                    {
                        "date": test_df["date"].values,
                        "actual": test_df["target"].values,
                        "prediction": result["predictions"],
                        "model": model_name,
                    }
                )
            )
        prediction_df = pd.concat(predictions, ignore_index=True)

        st.subheader("Model Comparison")
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader(f"{selected_model} Forecast")
        st.pyplot(build_prediction_plot(prediction_df, selected_model))

        st.subheader("Prediction Table")
        st.dataframe(
            prediction_df[prediction_df["model"] == selected_model].reset_index(drop=True),
            use_container_width=True,
        )

        if not metrics_df.empty:
            best_model = metrics_df.iloc[0]["Model"]
            st.success(f"Best model on RMSE: {best_model}")

    except Exception as exc:
        st.error(f"Forecasting failed safely: {exc}")
else:
    st.info("Choose columns and click 'Run Forecasting Pipeline'.")