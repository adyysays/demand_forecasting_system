from __future__ import annotations

import numpy as np
import pandas as pd


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()
    feature_df["year"] = feature_df["date"].dt.year
    feature_df["month"] = feature_df["date"].dt.month
    feature_df["day"] = feature_df["date"].dt.day
    feature_df["quarter"] = feature_df["date"].dt.quarter
    return feature_df


def create_lag_rolling_features(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    feature_df = create_time_features(df)
    for lag in [1, 2, 3]:
        feature_df[f"lag_{lag}"] = feature_df[target_col].shift(lag)
    feature_df["rolling_mean_3"] = feature_df[target_col].shift(1).rolling(window=3).mean()
    feature_df["rolling_mean_6"] = feature_df[target_col].shift(1).rolling(window=6).mean()
    return feature_df.dropna().reset_index(drop=True)


def train_test_split_time_series(df: pd.DataFrame, test_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if test_size <= 0 or test_size >= len(df):
        raise ValueError("test_size must be smaller than the number of rows.")
    train_df = df.iloc[:-test_size].copy()
    test_df = df.iloc[-test_size:].copy()
    return train_df, test_df


def create_lstm_sequences(series: pd.Series, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    values = series.to_numpy(dtype=float)
    X, y = [], []
    for index in range(sequence_length, len(values)):
        X.append(values[index - sequence_length:index])
        y.append(values[index])
    X_arr = np.array(X)
    y_arr = np.array(y)
    return X_arr.reshape((X_arr.shape[0], X_arr.shape[1], 1)), y_arr
