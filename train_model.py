import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load feature-engineered data
df = pd.read_csv("data/retail_sales_features.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

print("Feature-engineered data loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# Features used by the model
features = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "price",
    "promo",
    "weekday",
    "month"
]

target = "sales"

# Create X and y
X = df[features]
y = df[target]

print("\nNumber of features:", len(features))
print("Features:", features)

print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nTarget statistics:")
print(y.describe())

# --------------------------------------------------
# Train-Test Split
# --------------------------------------------------

# Sort by date
df = df.sort_values("date")

# Use the last 20% of the data for testing
split_index = int(len(df) * 0.80)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

print("\nTrain/Test Split:")
print("Training rows:", len(train))
print("Testing rows:", len(test))

print("\nTraining period:")
print(train["date"].min(), "to", train["date"].max())

print("\nTesting period:")
print(test["date"].min(), "to", test["date"].max())

# --------------------------------------------------
# Prepare training and testing data
# --------------------------------------------------

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# --------------------------------------------------
# Train Random Forest
# --------------------------------------------------

print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model trained successfully!")

# --------------------------------------------------
# Make predictions
# --------------------------------------------------

predictions = model.predict(X_test)

print("\nFirst 10 predictions:")
print(predictions[:10])

# --------------------------------------------------
# Evaluate model
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("\nModel Performance:")
print("MAE:", mae)
print("RMSE:", rmse)

# --------------------------------------------------
# Actual vs Predicted Sales
# --------------------------------------------------

results = pd.DataFrame({
    "date": test["date"].values,
    "actual_sales": y_test.values,
    "predicted_sales": predictions
})

print("\nActual vs Predicted Sales:")
print(results.head(20))


# --------------------------------------------------
# Feature Importance
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.bar(
    importance["feature"],
    importance["importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# Baseline Model: Last Week's Sales
# --------------------------------------------------

baseline_predictions = test["lag_7"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

print("\nBaseline Performance (lag_7):")
print("Baseline MAE:", baseline_mae)
print("Baseline RMSE:", baseline_rmse)

print("\nModel Comparison:")
print("Random Forest MAE:", mae)
print("Baseline MAE:", baseline_mae)

print("Random Forest RMSE:", rmse)
print("Baseline RMSE:", baseline_rmse)

# --------------------------------------------------
# Actual vs Predicted Graph
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    y_test.values[:200],
    label="Actual Sales"
)

plt.plot(
    predictions[:200],
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Data Points")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.show()

# --------------------------------------------------
# Save trained model
# --------------------------------------------------

import joblib

joblib.dump(model, "random_forest_model.pkl")

print("\nModel saved successfully!")