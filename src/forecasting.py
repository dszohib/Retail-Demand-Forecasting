import os
import pandas as pd
import joblib

MODEL_PATH = "models/arima_model.pkl"
DATA_PATH = "data/processed/airline_passengers_processed.csv"
FORECAST_PATH = "reports/future_forecast.csv"

def generate_forecast(steps=12):
    print("📈 Generating future forecast...")

    os.makedirs("reports", exist_ok=True)

    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    last_date = df["Date"].max()

    forecast_values = model.forecast(steps=steps)

    future_dates = pd.date_range(start=last_date, periods=steps+1, freq="MS")[1:]

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecasted_Sales": forecast_values
    })

    forecast_df.to_csv(FORECAST_PATH, index=False)

    print("✅ Forecast saved at:", FORECAST_PATH)
    print(forecast_df.head())

if __name__ == "__main__":
    generate_forecast(steps=12)
