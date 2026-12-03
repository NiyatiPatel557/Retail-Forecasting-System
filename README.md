# 📊 Retail Sales Forecasting System

## 📌 Project Overview

The Retail Sales Forecasting System is a Machine Learning based application
designed to predict future sales of products across different stores.

The system analyzes historical retail sales data and uses a Random Forest
Regression model to forecast future product demand.

The project also provides an interactive Streamlit dashboard where users
can select a store, select a product, choose the number of forecast days,
and generate future sales predictions.

---

## 🎯 Objectives

The main objectives of this project are:

- Analyze historical retail sales data.
- Identify sales patterns and trends.
- Study the effect of promotions on sales.
- Create useful features for Machine Learning.
- Train a Random Forest Regression model.
- Predict future product sales.
- Compare the Machine Learning model with a baseline method.
- Provide an interactive forecasting dashboard.

---

## 📂 Dataset

The dataset contains approximately 1 million retail sales records.

The main columns are:

| Column | Description |
|---|---|
| date | Date of the sales record |
| store_id | Store identifier |
| item_id | Product identifier |
| sales | Number of units sold |
| price | Product price |
| promo | Promotion indicator |
| weekday | Day of the week |
| month | Month of the year |

The dataset contains:

- 12 stores
- 50 products
- 1,048,575 records
- No missing values
- No duplicate rows
- No negative sales values

---

## 🔍 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset.

The analysis included:

- Total daily sales trends
- Top-selling products
- Average sales during promotions
- Average sales by weekday
- Average sales by month
- Zero-demand analysis

### Important Findings

Promotion has a noticeable relationship with sales.

Average sales:

- Without promotion: approximately 28.45 units
- With promotion: approximately 42.77 units

The analysis also showed seasonal patterns in sales over time.

---

## ⚙️ Feature Engineering

Several features were created for the forecasting model.

### Lag Features

- lag_1
- lag_7
- lag_14

These represent sales from previous days.

### Rolling Features

- rolling_mean_7
- rolling_mean_14
- rolling_mean_28
- rolling_std_7

These capture recent sales trends and variation.

### Calendar Features

- weekday
- month

Other model features include:

- price
- promo

---

## 🤖 Machine Learning Model

A Random Forest Regression model was used for sales forecasting.

The model learns relationships between historical sales patterns,
promotions, price and calendar information.

The trained model is saved as:

`random_forest_model.pkl`

---

## 📊 Model Performance

The Random Forest model was compared with a simple lag-7 baseline.

| Model | MAE | RMSE |
|---|---:|---:|
| Random Forest | 2.68 | 3.36 |
| Baseline | 5.66 | 8.56 |

The Random Forest model achieved lower MAE and RMSE than the baseline,
indicating better prediction performance on the test data.

---

## 🔍 Feature Importance

The Random Forest model identified the following important features:

1. lag_7
2. lag_14
3. rolling_mean_14
4. promo
5. weekday
6. rolling_mean_28
7. month
8. lag_1
9. rolling_mean_7
10. rolling_std_7
11. price

The most important feature was `lag_7`, showing that sales from the same
weekday in the previous week are highly useful for predicting future sales.

---

## 🖥️ Application

The project includes an interactive Streamlit dashboard.

Users can:

- Select a store.
- Select a product.
- Select the forecast period.
- Generate future sales predictions.
- View historical sales.
- View forecasted sales.
- View forecast statistics.
- Download forecast results as a CSV file.
- View model performance.
- View feature importance.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit
- Microsoft Excel
- VS Code

---

## 📁 Project Structure

```text
Retail-Forecasting-System/
│
├── app.py
├── data_cleaning.py
├── eda.py
├── features.py
├── train_model.py
├── forecast.py
├── feature_importance.py
├── model_metrics.py
├── random_forest_model.pkl
├── README.md
│
└── data/
    ├── retail_sales.csv
    ├── retail_sales_cleaned.csv
    └── feature_importance.csv