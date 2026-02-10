import os
import pandas as pd

RAW_PATH = "data/raw/airline_passengers.csv"
PROCESSED_PATH = "data/processed/airline_passengers_processed.csv"

def preprocess():
    print("⚙️ Preprocessing dataset...")

    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    df.columns = ["Date", "Sales"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    df.to_csv(PROCESSED_PATH, index=False)

    print("✅ Preprocessing complete!")
    print("📂 Saved at:", PROCESSED_PATH)
    print(df.head())

if __name__ == "__main__":
    preprocess()
