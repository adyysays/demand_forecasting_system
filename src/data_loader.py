from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip().lower().replace(" ", "_") for column in df.columns]
    return df


def load_dataset(
    file_path: str | Path | None = None,
    uploaded_file: BinaryIO | None = None,
) -> pd.DataFrame:
    """Load data from disk or a Streamlit upload object."""
    if uploaded_file is not None:
        content = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        name = getattr(uploaded_file, "name", "uploaded.csv").lower()
        if name.endswith(".csv"):
            try:
                df = pd.read_csv(StringIO(content.decode("utf-8")))
            except UnicodeDecodeError:
                df = pd.read_csv(BytesIO(content), encoding="latin1")
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(BytesIO(content))
        else:
            raise ValueError("Unsupported uploaded file format. Please upload CSV, XLSX, or XLS.")
        return _normalize_columns(df)

    if file_path is None:
        raise ValueError("Either file_path or uploaded_file must be provided.")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError("Unsupported file format. Please use CSV, XLSX, or XLS.")

    return _normalize_columns(df)


def infer_frequency(date_series: pd.Series) -> str | None:
    sorted_dates = pd.Series(pd.to_datetime(date_series, errors="coerce")).dropna().sort_values()
    if len(sorted_dates) < 3:
        return None

    inferred = pd.infer_freq(sorted_dates)
    if inferred:
        return inferred

    diffs = sorted_dates.diff().dropna().dt.days
    if diffs.empty:
        return None

    median_gap = diffs.median()
    if median_gap <= 2:
        return "D"
    if median_gap <= 10:
        return "W"
    if median_gap <= 20:
        return "2W"
    if median_gap <= 35:
        return "MS"
    if median_gap <= 100:
        return "QS"
    return None


def preprocess_dataset(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    freq: str | None = None,
) -> pd.DataFrame:
    """Clean a time series dataset into a standardized schema."""
    working_df = _normalize_columns(df)
    date_col = date_col.strip().lower().replace(" ", "_")
    target_col = target_col.strip().lower().replace(" ", "_")

    required_columns = {date_col, target_col}
    missing_columns = required_columns - set(working_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    working_df = working_df[[date_col, target_col]].copy()
    working_df[date_col] = pd.to_datetime(working_df[date_col], errors="coerce")
    working_df[target_col] = pd.to_numeric(working_df[target_col], errors="coerce")

    working_df = working_df.dropna(subset=[date_col])
    if working_df.empty:
        raise ValueError("No valid dates were found in the selected date column.")

    working_df = working_df.sort_values(date_col).drop_duplicates(subset=[date_col])
    working_df = working_df.set_index(date_col)

    chosen_freq = freq or infer_frequency(working_df.index.to_series())
    if chosen_freq:
        try:
            working_df = working_df.asfreq(chosen_freq)
        except Exception:
            pass

    if working_df[target_col].notna().sum() == 0:
        raise ValueError("The selected target column does not contain any numeric values.")

    working_df[target_col] = (
        working_df[target_col]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
    )

    working_df = working_df.reset_index()
    working_df.columns = ["date", "target"]

    if len(working_df) < 8:
        raise ValueError("The dataset is too small after preprocessing. Please upload at least 8 dated rows.")

    return working_df
