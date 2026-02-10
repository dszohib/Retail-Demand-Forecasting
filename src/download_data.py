import os
import pandas as pd

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
save_path = "data/raw/airline_passengers.csv"

def download_data():
    os.makedirs("data/raw", exist_ok=True)

    df = pd.read_csv(url)
    df.to_csv(save_path, index=False)

    print("✅ Dataset downloaded successfully!")
    print("📂 Saved at:", save_path)
    print(df.head())

if __name__ == "__main__":
    download_data()
