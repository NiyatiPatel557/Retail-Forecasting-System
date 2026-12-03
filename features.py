import pandas as pd

# Load cleaned data
df = pd.read_csv("data/retail_sales_cleaned.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Sort data properly
df = df.sort_values(["store_id", "item_id", "date"])

print("Data loaded and sorted!")

# --------------------------------------------------
# 1. Lag Features
# --------------------------------------------------

group = df.groupby(["store_id", "item_id"])["sales"]

df["lag_1"] = group.shift(1)
df["lag_7"] = group.shift(7)
df["lag_14"] = group.shift(14)

# --------------------------------------------------
# 2. Rolling Mean Features
# --------------------------------------------------

df["rolling_mean_7"] = (
    df.groupby(["store_id", "item_id"])["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["rolling_mean_14"] = (
    df.groupby(["store_id", "item_id"])["sales"]
    .transform(lambda x: x.shift(1).rolling(14).mean())
)

df["rolling_mean_28"] = (
    df.groupby(["store_id", "item_id"])["sales"]
    .transform(lambda x: x.shift(1).rolling(28).mean())
)

# --------------------------------------------------
# 3. Rolling Standard Deviation
# --------------------------------------------------

df["rolling_std_7"] = (
    df.groupby(["store_id", "item_id"])["sales"]
    .transform(lambda x: x.shift(1).rolling(7).std())
)

# --------------------------------------------------
# Check the new features
# --------------------------------------------------

print("\nNew columns:")
print(df.columns.tolist())

print("\nSample of engineered features:")
print(
    df[
        [
            "date",
            "store_id",
            "item_id",
            "sales",
            "lag_1",
            "lag_7",
            "lag_14",
            "rolling_mean_7",
            "rolling_mean_14",
            "rolling_mean_28",
            "rolling_std_7"
        ]
    ].head(40)
)

# --------------------------------------------------
# Remove rows where lag/rolling features are unavailable
# --------------------------------------------------

feature_columns = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7"
]

df = df.dropna(subset=feature_columns)

print("\nRows after removing unavailable feature rows:")
print(len(df))

# --------------------------------------------------
# Save feature-engineered dataset
# --------------------------------------------------

df.to_csv("data/retail_sales_features.csv", index=False)

print("\nFeature-engineered dataset saved successfully!")