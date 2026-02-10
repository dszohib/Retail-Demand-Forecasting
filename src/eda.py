import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data/processed/airline_passengers_processed.csv"

def run_eda():
    print("📊 Running EDA...")

    os.makedirs("reports", exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    print("Shape:", df.shape)
    print(df.describe())

    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Sales"])
    plt.title("Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid()
    plt.savefig("reports/sales_trend.png")
    plt.close()

    print("✅ EDA report saved in reports/sales_trend.png")

if __name__ == "__main__":
    run_eda()
