from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DB_PATH, DEFAULT_SEQUENCE_LENGTH, DEFAULT_TEST_SIZE, MODEL_DIR, PROCESSED_DATA_DIR
from src.data_loader import load_dataset, preprocess_dataset
from src.database import read_from_sqlite, write_to_sqlite
from src.eda import save_eda_plots
from src.evaluate import build_metrics_table
from src.features import train_test_split_time_series
from src.models import train_and_compare_models


def run_pipeline(
    source_path: str | Path,
    date_col: str,
    target_col: str,
    test_size: int = DEFAULT_TEST_SIZE,
    output_dir: str | Path = PROCESSED_DATA_DIR,
    db_path: str | Path = DB_PATH,
    model_dir: str | Path = MODEL_DIR,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> dict[str, object]:
    raw_df = load_dataset(file_path=source_path)
    clean_df = preprocess_dataset(raw_df, date_col=date_col, target_col=target_col)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_dir / "clean_demand_data.csv", index=False)

    write_to_sqlite(clean_df, db_path=db_path)
    sql_df = read_from_sqlite(db_path=db_path)

    train_df, test_df = train_test_split_time_series(sql_df, test_size=test_size)
    eda_paths = save_eda_plots(sql_df, output_dir / "eda")
    results = train_and_compare_models(
        train_df=train_df,
        test_df=test_df,
        model_dir=model_dir,
        sequence_length=sequence_length,
    )
    metrics_df = build_metrics_table(results)

    prediction_frames = []
    for model_name, result in results.items():
        prediction_frames.append(
            pd.DataFrame(
                {
                    "date": test_df["date"].values,
                    "actual": test_df["target"].values,
                    "prediction": result["predictions"],
                    "model": model_name,
                }
            )
        )
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    predictions_df.to_csv(output_dir / "forecast_predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)

    return {
        "clean_df": clean_df,
        "sql_df": sql_df,
        "train_df": train_df,
        "test_df": test_df,
        "results": results,
        "metrics_df": metrics_df,
        "predictions_df": predictions_df,
        "eda_paths": eda_paths,
    }
