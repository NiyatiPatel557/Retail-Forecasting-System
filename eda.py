import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned data
df = pd.read_csv("data/retail_sales_cleaned.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

print("Dataset loaded successfully!")

# Basic information
print("\nNumber of rows:", len(df))
print("Number of stores:", df["store_id"].nunique())
print("Number of items:", df["item_id"].nunique())

# --------------------------------------------------
# 1. Total sales over time
# --------------------------------------------------

daily_sales = df.groupby("date")["sales"].sum()

plt.figure(figsize=(12, 5))
plt.plot(daily_sales.index, daily_sales.values)
plt.title("Total Daily Sales")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 2. Top 10 items by total sales
# --------------------------------------------------

item_sales = (
    df.groupby("item_id")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 items by total sales:")
print(item_sales)

plt.figure(figsize=(10, 5))
item_sales.sort_values().plot(kind="barh")
plt.title("Top 10 Items by Total Sales")
plt.xlabel("Total Units Sold")
plt.ylabel("Item")
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 3. Promotion vs normal sales
# --------------------------------------------------

promo_sales = df.groupby("promo")["sales"].mean()

print("\nAverage sales:")
print(promo_sales)

plt.figure(figsize=(6, 4))
promo_sales.plot(kind="bar")
plt.title("Average Sales: Promotion vs No Promotion")
plt.xlabel("Promotion (0 = No, 1 = Yes)")
plt.ylabel("Average Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 4. Zero-demand percentage (P0)
# --------------------------------------------------

p0 = (
    df.groupby("item_id")["sales"]
    .apply(lambda x: (x == 0).mean())
    .sort_values(ascending=False)
)

print("\nTop 10 items with highest zero-demand percentage:")
print(p0.head(10))

print("\nP0 statistics:")
print(p0.describe())

# --------------------------------------------------
# 5. Sales by weekday
# --------------------------------------------------

weekday_sales = df.groupby("weekday")["sales"].mean()

print("\nAverage sales by weekday:")
print(weekday_sales)

plt.figure(figsize=(8, 5))
weekday_sales.plot(kind="bar")
plt.title("Average Sales by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 6. Sales by month
# --------------------------------------------------

monthly_sales = df.groupby("month")["sales"].mean()

print("\nAverage sales by month:")
print(monthly_sales)

plt.figure(figsize=(8, 5))
monthly_sales.plot(kind="bar")
plt.title("Average Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()