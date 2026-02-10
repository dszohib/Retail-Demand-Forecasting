import os
import pandas as pd
import joblib
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

DATA_PATH = "data/processed/airline_passengers_processed.csv"
MODEL_PATH = "models/arima_model.pkl"

def train_model():
    print("🤖 Training ARIMA model...")

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    df.set_index("Date", inplace=True)

    # Train-test split (last 12 months for testing)
    train = df.iloc[:-12]
    test = df.iloc[-12:]

    model = ARIMA(train["Sales"], order=(5, 1, 0))
    model_fit = model.fit()

    predictions = model_fit.forecast(steps=12)

    mae = mean_absolute_error(test["Sales"], predictions)
    rmse = np.sqrt(mean_squared_error(test["Sales"], predictions))

    with open("reports/model_performance.txt", "w") as f:
        f.write(f"MAE: {mae}\n")
        f.write(f"RMSE: {rmse}\n")

    joblib.dump(model_fit, MODEL_PATH)

    print("✅ Model trained successfully!")
    print("📌 Saved model:", MODEL_PATH)
    print("📌 MAE:", mae)
    print("📌 RMSE:", rmse)

if __name__ == "__main__":
    train_model()
