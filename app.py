import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")

DATA_PATH = "data/processed/airline_passengers_processed.csv"
MODEL_PATH = "models/arima_model.pkl"

st.title("📊 Sales Forecasting Dashboard (Time Series)")
st.write("This project uses ARIMA Time Series model for forecasting.")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

st.subheader("📌 Dataset Preview")
st.dataframe(df.head(10))

st.subheader("📈 Sales Trend")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df["Date"], df["Sales"])
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Sales Over Time")
ax.grid()
st.pyplot(fig)

st.sidebar.header("Forecast Settings")
steps = st.sidebar.slider("Months to Forecast", 1, 36, 12)

model = joblib.load(MODEL_PATH)
forecast = model.forecast(steps=steps)

future_dates = pd.date_range(start=df["Date"].max(), periods=steps+1, freq="MS")[1:]
forecast_df = pd.DataFrame({"Date": future_dates, "Forecasted_Sales": forecast})

st.subheader("🔮 Future Sales Forecast")
st.dataframe(forecast_df)

fig2, ax2 = plt.subplots(figsize=(12, 5))
ax2.plot(df["Date"], df["Sales"], label="Actual Sales")
ax2.plot(forecast_df["Date"], forecast_df["Forecasted_Sales"], label="Forecast")
ax2.set_xlabel("Date")
ax2.set_ylabel("Sales")
ax2.set_title("Actual vs Forecasted Sales")
ax2.grid()
ax2.legend()
st.pyplot(fig2)

st.success("✅ Forecast Generated Successfully!")
