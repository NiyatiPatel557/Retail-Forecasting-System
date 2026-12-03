import pandas as pd

# Load dataset
df = pd.read_csv("data/retail_sales.csv")

# Show first 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Show dataset information
print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check negative sales
print("\nNegative sales:")
print((df["sales"] < 0).sum())

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"], dayfirst=True)

print("\nDate range:")
print("Start:", df["date"].min())
print("End:", df["date"].max())

# Number of stores and items
print("\nNumber of stores:", df["store_id"].nunique())
print("Number of items:", df["item_id"].nunique())

# Save cleaned dataset
df.to_csv("data/retail_sales_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")