import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from model_metrics import (
    MODEL_MAE,
    MODEL_RMSE,
    BASELINE_MAE,
    BASELINE_RMSE
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# ==================================================
# LOAD MODEL AND DATA
# ==================================================

model = joblib.load("random_forest_model.pkl")

df = pd.read_csv(
    "data/retail_sales_cleaned.csv"
)

df["date"] = pd.to_datetime(
    df["date"]
)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("📊 Forecast Settings")

st.sidebar.write(
    "Select the store, item and forecast period."
)

store = st.sidebar.selectbox(
    "🏪 Select Store",
    sorted(df["store_id"].unique())
)

item = st.sidebar.selectbox(
    "📦 Select Item",
    sorted(df["item_id"].unique())
)

forecast_days = st.sidebar.slider(
    "📅 Forecast Days",
    min_value=1,
    max_value=30,
    value=7
)

generate = st.sidebar.button(
    "🔮 Generate Forecast",
    use_container_width=True
)

st.sidebar.divider()

st.sidebar.info(
    "Model: Random Forest Regression\n\n"
    "Forecast horizon: 1–30 days"
)

# ==================================================
# MAIN HEADER
# ==================================================

st.title(
    "📊 Retail Sales Forecasting System"
)

st.write(
    "Predict future product demand using "
    "Machine Learning."
)

st.divider()

# ==================================================
# PROJECT OVERVIEW
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "🏪 Stores",
        df["store_id"].nunique()
    )

with col2:

    st.metric(
        "📦 Products",
        df["item_id"].nunique()
    )

with col3:

    st.metric(
        "📅 Historical Records",
        f"{len(df):,}"
    )

    # ==================================================
# HISTORICAL SALES ANALYSIS
# ==================================================

st.header("📊 Historical Sales Analysis")

historical_data = df[
    (df["store_id"] == store) &
    (df["item_id"] == item)
].copy()

historical_data = historical_data.sort_values(
    "date"
)

# Last 30 days
recent_data = historical_data.tail(30)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Average Sales",
        f"{recent_data['sales'].mean():.2f}"
    )

with col2:
    st.metric(
        "Maximum Sales",
        f"{recent_data['sales'].max():.0f}"
    )

with col3:
    st.metric(
        "Minimum Sales",
        f"{recent_data['sales'].min():.0f}"
    )

# Historical chart

historical_chart = recent_data[
    ["date", "sales"]
].copy()

historical_chart = historical_chart.rename(
    columns={
        "date": "Date",
        "sales": "Sales"
    }
)

historical_chart = historical_chart.set_index(
    "Date"
)

st.line_chart(
    historical_chart["Sales"]
)

# ==================================================
# FORECAST
# ==================================================

if generate:

    product_data = df[
        (df["store_id"] == store) &
        (df["item_id"] == item)
    ].copy()

    product_data = product_data.sort_values(
        "date"
    )

    if len(product_data) < 28:

        st.error(
            "Not enough historical data "
            "for this store and item."
        )

    else:

        # ------------------------------------------
        # Historical data
        # ------------------------------------------

        sales_history = list(
            product_data["sales"].values
        )

        last_date = product_data[
            "date"
        ].max()

        price = product_data[
            "price"
        ].iloc[-1]

        promo = product_data[
            "promo"
        ].iloc[-1]

        predictions = []

        # ------------------------------------------
        # Generate predictions
        # ------------------------------------------

        for i in range(
            1,
            int(forecast_days) + 1
        ):

            forecast_date = (
                last_date +
                pd.Timedelta(days=i)
            )

            # Lag features

            lag_1 = sales_history[-1]

            lag_7 = sales_history[-7]

            lag_14 = sales_history[-14]

            # Rolling features

            rolling_mean_7 = np.mean(
                sales_history[-7:]
            )

            rolling_mean_14 = np.mean(
                sales_history[-14:]
            )

            rolling_mean_28 = np.mean(
                sales_history[-28:]
            )

            rolling_std_7 = np.std(
                sales_history[-7:],
                ddof=1
            )

            # Calendar features

            weekday = (
                forecast_date.dayofweek
            )

            month = (
                forecast_date.month
            )

            # Model input

            input_data = pd.DataFrame([{

                "lag_1": lag_1,

                "lag_7": lag_7,

                "lag_14": lag_14,

                "rolling_mean_7":
                    rolling_mean_7,

                "rolling_mean_14":
                    rolling_mean_14,

                "rolling_mean_28":
                    rolling_mean_28,

                "rolling_std_7":
                    rolling_std_7,

                "price":
                    price,

                "promo":
                    promo,

                "weekday":
                    weekday,

                "month":
                    month

            }])

            # Prediction

            prediction = model.predict(
                input_data
            )[0]

            prediction = max(
                0,
                prediction
            )

            predictions.append({

                "Date":
                    forecast_date,

                "Predicted Sales":
                    round(
                        prediction,
                        2
                    )

            })

            # Add prediction to history

            sales_history.append(
                prediction
            )

        # ------------------------------------------
        # Forecast DataFrame
        # ------------------------------------------

        forecast_df = pd.DataFrame(
            predictions
        )

        # ==================================================
        # FORECAST RESULTS
        # ==================================================

        st.header(
            "🔮 Sales Forecast"
        )

        st.write(
            f"Forecast for **{item}** "
            f"at **{store}**"
        )

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        # ==================================================
        # FORECAST SUMMARY
        # ==================================================

        total_forecast = (
            forecast_df[
                "Predicted Sales"
            ].sum()
        )

        average_forecast = (
            forecast_df[
                "Predicted Sales"
            ].mean()
        )

        highest_forecast = (
            forecast_df[
                "Predicted Sales"
            ].max()
        )

        lowest_forecast = (
            forecast_df[
                "Predicted Sales"
            ].min()
        )

        st.subheader(
            "📊 Forecast Summary"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Forecast",
                f"{total_forecast:.0f} units"
            )

        with col2:

            st.metric(
                "Average / Day",
                f"{average_forecast:.2f}"
            )

        with col3:

            st.metric(
                "Highest Day",
                f"{highest_forecast:.2f}"
            )

        with col4:

            st.metric(
                "Lowest Day",
                f"{lowest_forecast:.2f}"
            )

        # ==================================================
        # HISTORICAL + FORECAST GRAPH
        # ==================================================

        st.subheader(
            "📈 Historical Sales vs Forecast"
        )

        historical = product_data[
            ["date", "sales"]
        ].tail(30).copy()

        historical = historical.rename(
            columns={
                "date": "Date",
                "sales": "Actual Sales"
            }
        )

        historical = historical.set_index(
            "Date"
        )

        forecast_chart = forecast_df.copy()

        forecast_chart = forecast_chart.set_index(
            "Date"
        )

        chart_data = pd.concat(
            [
                historical,
                forecast_chart
            ],
            axis=1
        )

        st.line_chart(
            chart_data
        )

        # ==================================================
        # DOWNLOAD
        # ==================================================

        st.subheader(
            "⬇️ Download Forecast"
        )

        csv = forecast_df.to_csv(
            index=False
        )

        st.download_button(
            label="Download Forecast CSV",
            data=csv,
            file_name=(
                f"{store}_{item}_forecast.csv"
            ),
            mime="text/csv",
            use_container_width=True
        )

# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.divider()

st.header(
    "🤖 Model Performance"
)

st.write(
    "Comparison between the Random Forest "
    "model and the simple lag-7 baseline."
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Random Forest MAE",
        f"{MODEL_MAE:.2f}"
    )

with col2:

    st.metric(
        "Random Forest RMSE",
        f"{MODEL_RMSE:.2f}"
    )

with col3:

    st.metric(
        "Baseline MAE",
        f"{BASELINE_MAE:.2f}"
    )

with col4:

    st.metric(
        "Baseline RMSE",
        f"{BASELINE_RMSE:.2f}"
    )

st.success(
    f"Random Forest achieved an MAE of "
    f"{MODEL_MAE:.2f}, compared with "
    f"{BASELINE_MAE:.2f} for the baseline."
)

# ==================================================
# ABOUT
# ==================================================

st.divider()

st.header(
    "📌 About This Project"
)

st.write(
    """
    The Retail Sales Forecasting System uses
    Machine Learning to predict future product
    demand.

    The Random Forest Regression model uses
    historical sales, lag features, rolling
    averages, price, promotion, weekday and
    month information.

    The system can generate forecasts for
    different stores and products and allows
    users to download the forecast results.
    """
)

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

st.divider()

st.header(
    "🔍 Feature Importance"
)

st.write(
    "The chart shows which features had the greatest "
    "influence on the Random Forest model."
)

importance_df = pd.read_csv(
    "data/feature_importance.csv"
)

importance_chart = importance_df.sort_values(
    "Importance"
)

fig, ax = plt.subplots(
    figsize=(10, 5)
)

ax.barh(
    importance_chart["Feature"],
    importance_chart["Importance"]
)

ax.set_xlabel(
    "Importance"
)

ax.set_ylabel(
    "Feature"
)

ax.set_title(
    "Random Forest Feature Importance"
)

plt.tight_layout()

st.pyplot(fig)