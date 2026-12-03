import pandas as pd
import joblib

# Load trained model
model = joblib.load("random_forest_model.pkl")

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

# Create feature importance table
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

# Sort from highest to lowest
importance = importance.sort_values(
    "Importance",
    ascending=False
)

# Save the results
importance.to_csv(
    "data/feature_importance.csv",
    index=False
)

print("Feature importance saved successfully!")
print(importance)