from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def infer_data_granularity(df: pd.DataFrame) -> str:
    if len(df) < 3:
        return "unknown"
    diffs = df["date"].sort_values().diff().dropna().dt.days
    if diffs.empty:
        return "unknown"
    median_gap = diffs.median()
    if median_gap <= 2:
        return "daily"
    if median_gap <= 10:
        return "weekly"
    if median_gap <= 35:
        return "monthly"
    if median_gap <= 100:
        return "quarterly"
    return "irregular"


def plot_time_series(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    if df.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    ax.plot(df["date"], df["target"], color="#0f766e", linewidth=2)
    ax.set_title("Demand Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    fig.autofmt_xdate()
    return fig


def plot_seasonality(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    if df.empty or len(df) < 3:
        ax.text(0.5, 0.5, "Not enough data for seasonality plot", ha="center", va="center")
        ax.set_axis_off()
        return fig

    seasonal_df = df.copy()
    granularity = infer_data_granularity(seasonal_df)

    if granularity == "weekly":
        seasonal_df["season_bucket"] = seasonal_df["date"].dt.isocalendar().week.astype(int).astype(str)
        title = "Weekly Seasonality"
        xlabel = "Week of Year"
    elif granularity == "daily":
        seasonal_df["season_bucket"] = seasonal_df["date"].dt.day_name().str.slice(stop=3)
        day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        seasonal_df["season_bucket"] = pd.Categorical(
            seasonal_df["season_bucket"], categories=day_order, ordered=True
        )
        title = "Daily Seasonality"
        xlabel = "Day"
    else:
        seasonal_df["season_bucket"] = seasonal_df["date"].dt.month_name().str.slice(stop=3)
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        seasonal_df["season_bucket"] = pd.Categorical(
            seasonal_df["season_bucket"], categories=month_order, ordered=True
        )
        title = "Monthly Seasonality"
        xlabel = "Month"

    seasonal_df = seasonal_df.dropna(subset=["season_bucket", "target"])
    if seasonal_df.empty or seasonal_df["season_bucket"].nunique() < 2:
        ax.text(0.5, 0.5, "Not enough seasonal groups for boxplot", ha="center", va="center")
        ax.set_axis_off()
        return fig

    sns.boxplot(data=seasonal_df, x="season_bucket", y="target", ax=ax, color="#93c5fd")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Demand")
    ax.tick_params(axis="x", rotation=45)
    return fig


def plot_yearly_pattern(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    if df.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    yearly_df = df.copy()
    yearly_df["year"] = yearly_df["date"].dt.year.astype(str)

    if yearly_df["year"].nunique() <= 1:
        ax.plot(yearly_df["date"], yearly_df["target"], color="#7c3aed", linewidth=2)
        ax.set_title("Pattern Over Time")
    else:
        sns.lineplot(data=yearly_df, x="date", y="target", hue="year", palette="viridis", ax=ax, legend=False)
        ax.set_title("Yearly Pattern")

    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    fig.autofmt_xdate()
    return fig


def save_eda_plots(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "time_series.png": plot_time_series(df),
        "seasonality.png": plot_seasonality(df),
        "yearly_pattern.png": plot_yearly_pattern(df),
    }
    saved_paths = []
    for file_name, fig in figures.items():
        output_path = output_dir / file_name
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(output_path)
    return saved_paths
