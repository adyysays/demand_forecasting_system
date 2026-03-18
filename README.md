# End-to-End Demand Forecasting System using ML, DL, Time Series, SQL, and Streamlit

This project is a production-style demand forecasting system built with Python. It demonstrates a full workflow using a public airline passengers dataset, SQLite for data storage, classical time series forecasting with ARIMA, machine learning with Random Forest, deep learning with LSTM, and an interactive Streamlit dashboard.

## Project Overview

The pipeline covers:

- data loading from a public dataset or user-uploaded file
- cleaning and preprocessing with date parsing and missing-value handling
- EDA for trend and seasonality analysis
- feature engineering with lag, rolling mean, and calendar features
- model training with ARIMA, Random Forest, and LSTM
- evaluation with RMSE and MAE
- SQLite integration for querying data before modeling
- a Streamlit app for interactive exploration and forecasting

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Statsmodels
- TensorFlow / Keras
- SQLite
- Streamlit

## Project Structure

```text
project/
│── data/
│   ├── raw/
│   ├── processed/
│   └── demand_forecasting.db
│── models/
│── app/
│   └── streamlit_app.py
│── notebooks/
│   └── forecasting_walkthrough.ipynb
│── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── database.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── features.py
│   ├── models.py
│   └── pipeline.py
│── run_pipeline.py
│── requirements.txt
│── README.md
```

## Dataset

The bundled dataset is the classic public Airline Passengers monthly time series dataset stored in `data/raw/air_passengers.csv`.

Schema:

- `date`: monthly timestamp
- `passengers`: observed demand value

You can also upload your own CSV or Excel file through the Streamlit app if it follows the same two-column structure.

## Feature Engineering

The forecasting pipeline creates:

- lag features: `lag_1`, `lag_2`, `lag_3`
- rolling mean features: `rolling_mean_3`, `rolling_mean_6`
- date features: `year`, `month`, `day`, `quarter`

These features help the ML model learn short-term memory and seasonal structure from historical demand.

## Models Implemented

### 1. ARIMA

- library: `statsmodels`
- purpose: traditional statistical time series forecasting

### 2. Random Forest

- library: `scikit-learn`
- purpose: supervised regression using engineered lag and rolling features

### 3. LSTM

- library: `tensorflow.keras`
- purpose: sequence learning for nonlinear temporal patterns

## Model Evaluation

All models are evaluated on a holdout forecasting horizon using:

- RMSE
- MAE

The pipeline generates a comparison table and prediction output file under `data/processed/`.

## Setup Instructions

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the training pipeline

```bash
python run_pipeline.py
```

This will:

- clean the dataset
- save the cleaned data
- write the dataset into SQLite
- generate EDA charts
- train ARIMA, Random Forest, and LSTM models
- compare RMSE and MAE
- save forecasts and metrics

### 4. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

## Streamlit Features

The app supports:

- dataset upload
- raw and cleaned data preview
- EDA charts
- training all models in one click
- comparing evaluation scores
- selecting a model to visualize forecasts

## Outputs

After running the pipeline, you will see generated artifacts such as:

- `data/processed/clean_demand_data.csv`
- `data/processed/forecast_predictions.csv`
- `data/processed/model_metrics.csv`
- `data/processed/eda/time_series.png`
- `data/processed/eda/monthly_seasonality.png`
- `data/processed/eda/yearly_pattern.png`
- `models/random_forest.joblib`
- `models/lstm_model.keras`

## Screenshots

Add screenshots after running the Streamlit app:

- `screenshots/dashboard_overview.png`
- `screenshots/model_comparison.png`
- `screenshots/prediction_chart.png`

## Notes

- The default implementation uses monthly forecasting frequency.
- The system interpolates missing target values and standardizes column names.
- The app assumes uploaded files contain a date column and a target column matching the default airline dataset schema.

## Future Improvements

- add automatic column detection in the Streamlit UI
- support SARIMA and Prophet
- add experiment tracking and model versioning
- deploy the Streamlit app to the cloud

## Deploy on Render

This project includes a ready-to-use Render configuration:

- `render.yaml`
- `runtime.txt`
- `.streamlit/config.toml`

### Option 1. Deploy with `render.yaml` Blueprint

1. Push this project to GitHub.
2. In Render, click **New +** -> **Blueprint**.
3. Connect your GitHub repository.
4. Render will detect `render.yaml` and create the web service automatically.
5. Wait for the build to complete, then open the generated public URL.

### Option 2. Deploy as a Web Service manually

Use these settings in Render:

- Runtime: `Python`
- Build Command: `pip install --upgrade pip && pip install -r requirements.txt`
- Start Command: `streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT`
- Python Version: `3.11.9`

### Important Notes for Render

- The app must bind to `0.0.0.0` and use Render's `$PORT`, which is already configured.
- The first deployment may take longer because TensorFlow is a large dependency.
- If deployment memory or build time becomes an issue, consider making the LSTM model optional for cloud deployment.
