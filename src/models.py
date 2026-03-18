from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense

from src.evaluate import calculate_metrics
from src.features import create_lag_rolling_features, create_lstm_sequences


warnings.filterwarnings("ignore")


FEATURE_COLUMNS = [
    "year",
    "month",
    "day",
    "quarter",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_mean_6",
]


class ArimaForecaster:
    def __init__(self, order: tuple[int, int, int] = (2, 1, 2)) -> None:
        self.order = order
        self.model_fit = None

    def fit(self, train_df: pd.DataFrame) -> None:
        self.model_fit = ARIMA(train_df["target"], order=self.order).fit()

    def predict(self, steps: int) -> np.ndarray:
        if self.model_fit is None:
            raise ValueError("ARIMA model must be fit before prediction.")
        forecast = self.model_fit.forecast(steps=steps)
        return np.asarray(forecast)


class RandomForestForecaster:
    def __init__(self, random_state: int = 42) -> None:
        self.model = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            random_state=random_state,
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        feature_df = create_lag_rolling_features(train_df)
        self.model.fit(feature_df[FEATURE_COLUMNS], feature_df["target"])

    def predict(self, history_df: pd.DataFrame, horizon: int) -> np.ndarray:
        history = history_df.copy()
        predictions = []
        for _ in range(horizon):
            next_date = history["date"].max() + pd.offsets.MonthBegin(1)
            last_values = history["target"].tail(6).tolist()
            if len(last_values) < 6:
                raise ValueError("At least 6 observations are required for Random Forest forecasting.")
            next_row = pd.DataFrame(
                {
                    "date": [next_date],
                    "target": [np.nan],
                    "year": [next_date.year],
                    "month": [next_date.month],
                    "day": [next_date.day],
                    "quarter": [next_date.quarter],
                    "lag_1": [last_values[-1]],
                    "lag_2": [last_values[-2]],
                    "lag_3": [last_values[-3]],
                    "rolling_mean_3": [float(np.mean(last_values[-3:]))],
                    "rolling_mean_6": [float(np.mean(last_values[-6:]))],
                }
            )
            next_value = float(self.model.predict(next_row[FEATURE_COLUMNS])[0])
            history = pd.concat(
                [
                    history,
                    pd.DataFrame({"date": [next_date], "target": [next_value]}),
                ],
                ignore_index=True,
            )
            predictions.append(next_value)
        return np.array(predictions)

    def save(self, output_path: str | Path) -> None:
        joblib.dump(self.model, output_path)


class LSTMForecaster:
    def __init__(self, sequence_length: int = 12) -> None:
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.model = None
        self.history_series = None

    def _build_model(self) -> Sequential:
        model = Sequential(
            [
                LSTM(32, activation="tanh", input_shape=(self.sequence_length, 1)),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        return model

    def fit(self, train_df: pd.DataFrame, epochs: int = 60, batch_size: int = 8) -> None:
        self.history_series = train_df["target"].copy()
        scaled_values = self.scaler.fit_transform(train_df[["target"]]).flatten()
        if len(scaled_values) <= self.sequence_length:
            raise ValueError("Training data is too short for the configured LSTM sequence length.")
        X_train, y_train = create_lstm_sequences(pd.Series(scaled_values), self.sequence_length)
        self.model = self._build_model()
        early_stopping = EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)
        self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stopping],
        )

    def predict(self, horizon: int) -> np.ndarray:
        if self.model is None or self.history_series is None:
            raise ValueError("LSTM model must be fit before prediction.")

        scaled_history = self.scaler.transform(self.history_series.to_frame()).flatten().tolist()
        predictions = []
        for _ in range(horizon):
            window = np.array(scaled_history[-self.sequence_length:]).reshape(1, self.sequence_length, 1)
            next_scaled = float(self.model.predict(window, verbose=0)[0][0])
            scaled_history.append(next_scaled)
            predictions.append(next_scaled)
        return self.scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

    def save(self, output_path: str | Path) -> None:
        if self.model is None:
            raise ValueError("No LSTM model is available to save.")
        self.model.save(output_path)


def train_and_compare_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_dir: str | Path | None = None,
    sequence_length: int = 12,
) -> dict[str, dict]:
    model_dir = Path(model_dir) if model_dir is not None else None
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)

    horizon = len(test_df)
    y_true = test_df["target"].to_numpy()

    arima_model = ArimaForecaster()
    arima_model.fit(train_df)
    arima_predictions = arima_model.predict(horizon)

    rf_model = RandomForestForecaster()
    rf_model.fit(train_df)
    rf_predictions = rf_model.predict(train_df, horizon)

    lstm_model = LSTMForecaster(sequence_length=sequence_length)
    lstm_model.fit(train_df)
    lstm_predictions = lstm_model.predict(horizon)

    if model_dir is not None:
        rf_model.save(model_dir / "random_forest.joblib")
        lstm_model.save(model_dir / "lstm_model.keras")

    results = {
        "ARIMA": {
            "predictions": arima_predictions,
            "metrics": calculate_metrics(y_true, arima_predictions),
        },
        "Random Forest": {
            "predictions": rf_predictions,
            "metrics": calculate_metrics(y_true, rf_predictions),
        },
        "LSTM": {
            "predictions": lstm_predictions,
            "metrics": calculate_metrics(y_true, lstm_predictions),
        },
    }
    return results
