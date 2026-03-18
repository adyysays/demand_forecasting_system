from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def write_to_sqlite(df: pd.DataFrame, db_path: str | Path, table_name: str = "demand_data") -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        df.to_sql(table_name, connection, if_exists="replace", index=False)


def read_from_sqlite(db_path: str | Path, table_name: str = "demand_data") -> pd.DataFrame:
    with sqlite3.connect(db_path) as connection:
        query = f"SELECT date, target FROM {table_name} ORDER BY date"
        df = pd.read_sql_query(query, connection)
    df["date"] = pd.to_datetime(df["date"])
    return df
