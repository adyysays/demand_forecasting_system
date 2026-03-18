from __future__ import annotations

from src.config import DEFAULT_DATA_PATH, DEFAULT_DATE_COL, DEFAULT_TARGET_COL
from src.pipeline import run_pipeline


def main() -> None:
    results = run_pipeline(
        source_path=DEFAULT_DATA_PATH,
        date_col=DEFAULT_DATE_COL,
        target_col=DEFAULT_TARGET_COL,
    )
    print("Pipeline completed successfully.")
    print("\nModel comparison:")
    print(results["metrics_df"].to_string(index=False))


if __name__ == "__main__":
    main()
