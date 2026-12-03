import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# Load model and data
# --------------------------------------------------

model = joblib.load("random_forest_model.pkl")

df = pd.read_csv("data/retail_sales_cleaned.csv")

df["date"] = pd.to_datetime(df["date"])

# --------------------------------------------------
# Select store and item
# --------------------------------------------------

store = input("Enter store ID (example: store_1): ")
item = input("Enter item ID (example: item_1): ")
if store not in df["store_id"].unique():
    print("Invalid store ID!")
    exit()

if item not in df["item_id"].unique():
    print("Invalid item ID!")
    exit()

product_data = df[
    (df["store_id"] == store) &
    (df["item_id"] == item)
].copy()

product_data = product_data.sort_values("date")

print("Selected store:", store)
print("Selected item:", item)

print("Historical data:")
print(product_data.tail())

# --------------------------------------------------
# Forecast settings
# --------------------------------------------------

forecast_days = 7

last_date = product_data["date"].max()

print("\nLast historical date:", last_date)

# --------------------------------------------------
# Prepare historical sales
# --------------------------------------------------

sales_history = list(product_data["sales"].values)

# Use the latest known price and promotion
price = product_data["price"].iloc[-1]
promo = product_data["promo"].iloc[-1]

predictions = []

# --------------------------------------------------
# Generate forecasts
# --------------------------------------------------

for i in range(1, forecast_days + 1):

    forecast_date = last_date + pd.Timedelta(days=i)

    # Lag features
    lag_1 = sales_history[-1]
    lag_7 = sales_history[-7]
    lag_14 = sales_history[-14]

    # Rolling features
    rolling_mean_7 = np.mean(sales_history[-7:])
    rolling_mean_14 = np.mean(sales_history[-14:])
    rolling_mean_28 = np.mean(sales_history[-28:])
    rolling_std_7 = np.std(sales_history[-7:], ddof=1)

    weekday = forecast_date.dayofweek
    month = forecast_date.month

    # Create model input
    input_data = pd.DataFrame([{
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_14": rolling_mean_14,
        "rolling_mean_28": rolling_mean_28,
        "rolling_std_7": rolling_std_7,
        "price": price,
        "promo": promo,
        "weekday": weekday,
        "month": month
    }])

    # Predict
    prediction = model.predict(input_data)[0]

    # Sales cannot be negative
    prediction = max(0, prediction)

    predictions.append({
        "date": forecast_date,
        "store_id": store,
        "item_id": item,
        "predicted_sales": round(prediction, 2)
    })

    # Add prediction to history
    # This allows the next day's forecast to use today's prediction
    sales_history.append(prediction)

# --------------------------------------------------
# Display forecast
# --------------------------------------------------

forecast_df = pd.DataFrame(predictions)

print("\n7-Day Sales Forecast:")
print(forecast_df)

# --------------------------------------------------
# Save forecast
# --------------------------------------------------

forecast_df.to_csv(
    "data/sales_forecast.csv",
    index=False
)

print("\nForecast saved successfully!")