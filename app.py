import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")

    # Convert date columns
    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        dayfirst=True
    )

    # Remove missing Postal Code column if present
    if "Postal Code" in df.columns:
        df = df.drop(columns=["Postal Code"])

    # Create time features
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month

    return df


df = load_data()
# --------------------------------------------------
# XGBOOST FORECASTING FUNCTION
# --------------------------------------------------

def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


def run_xgboost_forecast(segment_df, horizon=3):

    # Create monthly sales data
    monthly = (
        segment_df
        .set_index("Order Date")
        .resample("ME")["Sales"]
        .sum()
        .reset_index()
    )

    # Create lag features
    data = monthly.copy()

    data["Lag 1"] = data["Sales"].shift(1)
    data["Lag 2"] = data["Sales"].shift(2)
    data["Lag 3"] = data["Sales"].shift(3)

    data["Rolling Mean 3"] = (
        data["Sales"]
        .shift(1)
        .rolling(window=3)
        .mean()
    )

    data["Month"] = data["Order Date"].dt.month
    data["Quarter"] = data["Order Date"].dt.quarter
    data["Season"] = data["Month"].apply(get_season)

    # Encode season
    data = pd.get_dummies(
        data,
        columns=["Season"],
        drop_first=False
    )

    season_columns = [
        "Season_Autumn",
        "Season_Spring",
        "Season_Summer",
        "Season_Winter"
    ]

    for column in season_columns:
        if column not in data.columns:
            data[column] = False

    # Remove rows without complete lag information
    model_data = data.dropna().reset_index(drop=True)

    features = [
        "Lag 1",
        "Lag 2",
        "Lag 3",
        "Rolling Mean 3",
        "Month",
        "Quarter",
        "Season_Autumn",
        "Season_Spring",
        "Season_Summer",
        "Season_Winter"
    ]

    X = model_data[features]
    y = model_data["Sales"]

    # ----------------------------------------------
    # MODEL EVALUATION USING LAST 3 MONTHS
    # ----------------------------------------------

    X_train = X.iloc[:-3]
    X_test = X.iloc[-3:]

    y_train = y.iloc[:-3]
    y_test = y.iloc[-3:]

    evaluation_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
        objective="reg:squarederror"
    )

    evaluation_model.fit(
        X_train,
        y_train
    )

    test_predictions = evaluation_model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        test_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            test_predictions
        )
    )

    # ----------------------------------------------
    # FINAL MODEL USING ALL AVAILABLE DATA
    # ----------------------------------------------

    final_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
        objective="reg:squarederror"
    )

    final_model.fit(X, y)

    # ----------------------------------------------
    # RECURSIVE FUTURE FORECAST
    # ----------------------------------------------

    sales_history = list(
        monthly["Sales"].values
    )

    last_date = monthly["Order Date"].max()

    future_dates = pd.date_range(
        start=last_date + pd.offsets.MonthEnd(1),
        periods=horizon,
        freq="ME"
    )

    predictions = []

    for future_date in future_dates:

        lag_1 = sales_history[-1]
        lag_2 = sales_history[-2]
        lag_3 = sales_history[-3]

        rolling_mean_3 = np.mean(
            sales_history[-3:]
        )

        month = future_date.month
        quarter = future_date.quarter
        season = get_season(month)

        future_row = pd.DataFrame({
            "Lag 1": [lag_1],
            "Lag 2": [lag_2],
            "Lag 3": [lag_3],
            "Rolling Mean 3": [rolling_mean_3],
            "Month": [month],
            "Quarter": [quarter],
            "Season_Autumn": [season == "Autumn"],
            "Season_Spring": [season == "Spring"],
            "Season_Summer": [season == "Summer"],
            "Season_Winter": [season == "Winter"]
        })

        future_row = future_row[features]

        prediction = final_model.predict(
            future_row
        )[0]

        predictions.append(prediction)
        sales_history.append(prediction)

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast": predictions
    })

    return monthly, forecast_df, mae, rmse
# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📊 Dashboard Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)

# --------------------------------------------------
# PAGE 1 — SALES OVERVIEW
# --------------------------------------------------

if page == "Sales Overview":

    st.title("📊 Sales Overview Dashboard")

    st.write(
        "Explore historical sales performance by year, "
        "month, region, and product category."
    )

    # Total sales metric
    st.metric(
        "Total Sales",
        f"{df['Sales'].sum():,.2f}"
    )

    # -------------------------------
    # TOTAL SALES BY YEAR
    # -------------------------------

    st.subheader("Total Sales by Year")

    yearly_sales = (
        df.groupby("Year")["Sales"]
        .sum()
        .reset_index()
    )

    st.bar_chart(
        yearly_sales,
        x="Year",
        y="Sales"
    )

    # -------------------------------
    # MONTHLY SALES TREND
    # -------------------------------

    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.set_index("Order Date")
        .resample("ME")["Sales"]
        .sum()
        .reset_index()
    )

    st.line_chart(
        monthly_sales,
        x="Order Date",
        y="Sales"
    )

    # -------------------------------
    # INTERACTIVE FILTERS
    # -------------------------------

    st.subheader("Sales by Region and Category")

    col1, col2 = st.columns(2)

    with col1:
        selected_region = st.selectbox(
            "Select Region",
            ["All"] + sorted(df["Region"].unique().tolist())
        )

    with col2:
        selected_category = st.selectbox(
            "Select Category",
            ["All"] + sorted(df["Category"].unique().tolist())
        )

    # Apply filters
    filtered_df = df.copy()

    if selected_region != "All":
        filtered_df = filtered_df[
            filtered_df["Region"] == selected_region
        ]

    if selected_category != "All":
        filtered_df = filtered_df[
            filtered_df["Category"] == selected_category
        ]

    # Display filtered sales
    filtered_monthly_sales = (
        filtered_df.set_index("Order Date")
        .resample("ME")["Sales"]
        .sum()
        .reset_index()
    )

    st.line_chart(
        filtered_monthly_sales,
        x="Order Date",
        y="Sales"
    )

    st.metric(
        "Filtered Total Sales",
        f"{filtered_df['Sales'].sum():,.2f}"
    )

# --------------------------------------------------
# OTHER PAGES — COMING NEXT
# --------------------------------------------------

elif page == "Forecast Explorer":

    st.title("🔮 Forecast Explorer")

    st.write(
        "Generate 1 to 3-month sales forecasts using the "
        "best-performing XGBoost model."
    )

    # ----------------------------------------------
    # SELECT FORECAST TYPE
    # ----------------------------------------------

    forecast_type = st.selectbox(
        "Select Forecast Type",
        ["Category", "Region"]
    )

    # ----------------------------------------------
    # SELECT CATEGORY OR REGION
    # ----------------------------------------------

    if forecast_type == "Category":

        selected_segment = st.selectbox(
            "Select Category",
            sorted(df["Category"].unique().tolist())
        )

        segment_df = df[
            df["Category"] == selected_segment
        ].copy()

    else:

        selected_segment = st.selectbox(
            "Select Region",
            sorted(df["Region"].unique().tolist())
        )

        segment_df = df[
            df["Region"] == selected_segment
        ].copy()

    # ----------------------------------------------
    # FORECAST HORIZON
    # ----------------------------------------------

    forecast_horizon = st.slider(
        "Select Forecast Horizon (Months)",
        min_value=1,
        max_value=3,
        value=3,
        step=1
    )

    # ----------------------------------------------
    # GENERATE FORECAST
    # ----------------------------------------------

    monthly_history, forecast_output, mae, rmse = (
        run_xgboost_forecast(
            segment_df,
            horizon=forecast_horizon
        )
    )

    # ----------------------------------------------
    # DISPLAY FORECAST CHART
    # ----------------------------------------------

    st.subheader(
        f"{selected_segment} Sales Forecast"
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        monthly_history["Order Date"],
        monthly_history["Sales"],
        label="Historical Sales"
    )

    ax.plot(
        forecast_output["Date"],
        forecast_output["Forecast"],
        marker="o",
        label="Forecast"
    )

    ax.set_title(
        f"{selected_segment}: Historical Sales and Future Forecast"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ----------------------------------------------
    # DISPLAY FORECAST TABLE
    # ----------------------------------------------

    st.subheader("Forecast Values")

    display_forecast = forecast_output.copy()

    display_forecast["Forecast"] = (
        display_forecast["Forecast"]
        .round(2)
    )

    st.dataframe(
        display_forecast,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # DISPLAY MODEL METRICS
    # ----------------------------------------------

    st.subheader("Model Performance")

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:
        st.metric(
            "MAE",
            f"{mae:,.2f}"
        )

    with metric_col2:
        st.metric(
            "RMSE",
            f"{rmse:,.2f}"
        )

    st.caption(
        "MAE and RMSE are calculated using the last "
        "3 historical months as a holdout test period."
    )

elif page == "Anomaly Report":

    st.title("⚠️ Anomaly Report")

    st.write(
        "Weekly sales anomalies detected using the "
        "Isolation Forest algorithm."
    )

    # ----------------------------------------------
    # CREATE WEEKLY SALES DATA
    # ----------------------------------------------

    weekly_sales = (
        df.set_index("Order Date")
        .resample("W")["Sales"]
        .sum()
        .reset_index()
    )

    # ----------------------------------------------
    # APPLY ISOLATION FOREST
    # ----------------------------------------------

    isolation_model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    weekly_sales["Anomaly"] = (
        isolation_model.fit_predict(
            weekly_sales[["Sales"]]
        )
    )

    # Keep only detected anomalies
    anomaly_data = weekly_sales[
        weekly_sales["Anomaly"] == -1
    ].copy()

    # ----------------------------------------------
    # DISPLAY SUMMARY
    # ----------------------------------------------

    st.metric(
        "Detected Anomalous Weeks",
        len(anomaly_data)
    )

    # ----------------------------------------------
    # ANOMALY CHART
    # ----------------------------------------------

    st.subheader("Weekly Sales Anomaly Chart")

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    ax.plot(
        weekly_sales["Order Date"],
        weekly_sales["Sales"],
        label="Weekly Sales"
    )

    ax.scatter(
        anomaly_data["Order Date"],
        anomaly_data["Sales"],
        marker="o",
        s=80,
        label="Detected Anomaly"
    )

    ax.set_title(
        "Weekly Sales Anomalies Detected by Isolation Forest"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ----------------------------------------------
    # ANOMALY TABLE
    # ----------------------------------------------

    st.subheader("Detected Anomaly Dates")

    anomaly_table = anomaly_data[
        ["Order Date", "Sales"]
    ].copy()

    anomaly_table["Sales"] = (
        anomaly_table["Sales"]
        .round(2)
    )

    st.dataframe(
        anomaly_table,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Isolation Forest was configured with a 5% contamination "
        "rate to identify unusually high or unusually low weekly sales."
    )

elif page == "Product Demand Segments":

    st.title("📦 Product Demand Segments")

    st.write(
        "Product sub-categories are segmented into demand groups "
        "using K-Means clustering based on sales volume, growth, "
        "volatility, and average order value."
    )

    # ----------------------------------------------
    # TOTAL SALES AND AVERAGE ORDER VALUE
    # ----------------------------------------------

    subcategory_features = (
        df.groupby("Sub-Category")
        .agg(
            Total_Sales=("Sales", "sum"),
            Average_Order_Value=("Sales", "mean")
        )
        .reset_index()
    )

    # ----------------------------------------------
    # YEAR-OVER-YEAR SALES GROWTH
    # ----------------------------------------------

    subcategory_yearly_sales = (
        df.groupby(
            ["Sub-Category", "Year"]
        )["Sales"]
        .sum()
        .unstack()
    )

    subcategory_yoy_growth = (
        subcategory_yearly_sales
        .pct_change(
            axis=1,
            fill_method=None
        )
        * 100
    )

    average_yoy_growth = (
        subcategory_yoy_growth
        .mean(axis=1)
        .reset_index()
    )

    average_yoy_growth.columns = [
        "Sub-Category",
        "Sales_Growth_Rate"
    ]

    # ----------------------------------------------
    # MONTHLY SALES VOLATILITY
    # ----------------------------------------------

    subcategory_monthly_sales = (
        df.groupby(
            [
                "Sub-Category",
                pd.Grouper(
                    key="Order Date",
                    freq="ME"
                )
            ]
        )["Sales"]
        .sum()
        .reset_index()
    )

    sales_volatility = (
        subcategory_monthly_sales
        .groupby("Sub-Category")["Sales"]
        .std()
        .reset_index()
    )

    sales_volatility.columns = [
        "Sub-Category",
        "Sales_Volatility"
    ]

    # ----------------------------------------------
    # MERGE ALL CLUSTERING FEATURES
    # ----------------------------------------------

    clustering_data = (
        subcategory_features
        .merge(
            average_yoy_growth,
            on="Sub-Category"
        )
        .merge(
            sales_volatility,
            on="Sub-Category"
        )
    )

    cluster_features = [
        "Total_Sales",
        "Sales_Growth_Rate",
        "Sales_Volatility",
        "Average_Order_Value"
    ]

    # ----------------------------------------------
    # STANDARDIZE FEATURES
    # ----------------------------------------------

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        clustering_data[cluster_features]
    )

    # ----------------------------------------------
    # K-MEANS CLUSTERING
    # ----------------------------------------------

    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    clustering_data["Cluster"] = (
        kmeans.fit_predict(
            scaled_features
        )
    )

    # Meaningful labels based on Task 6 results
    cluster_labels = {
        0: "High Value, High Volatility",
        1: "Low Volume, Stable Demand",
        2: "High Volume, Established Demand",
        3: "Rapidly Growing Demand"
    }

    clustering_data["Demand Segment"] = (
        clustering_data["Cluster"]
        .map(cluster_labels)
    )

    # ----------------------------------------------
    # PCA — REDUCE TO 2 DIMENSIONS
    # ----------------------------------------------

    pca = PCA(n_components=2)

    pca_components = pca.fit_transform(
        scaled_features
    )

    clustering_data["PCA1"] = (
        pca_components[:, 0]
    )

    clustering_data["PCA2"] = (
        pca_components[:, 1]
    )

    explained_variance = (
        pca.explained_variance_ratio_
        .sum()
        * 100
    )

    # ----------------------------------------------
    # DISPLAY PCA INFORMATION
    # ----------------------------------------------

    st.metric(
        "Variance Explained by 2 PCA Components",
        f"{explained_variance:.2f}%"
    )

    # ----------------------------------------------
    # CLUSTER CHART
    # ----------------------------------------------

    st.subheader(
        "Product Demand Cluster Visualization"
    )

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    for segment in (
        clustering_data[
            "Demand Segment"
        ].unique()
    ):

        cluster_points = (
            clustering_data[
                clustering_data[
                    "Demand Segment"
                ] == segment
            ]
        )

        ax.scatter(
            cluster_points["PCA1"],
            cluster_points["PCA2"],
            s=120,
            label=segment
        )

    # Add sub-category labels
    for _, row in clustering_data.iterrows():

        ax.annotate(
            row["Sub-Category"],
            (
                row["PCA1"],
                row["PCA2"]
            ),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_title(
        "Product Demand Segmentation using K-Means and PCA"
    )

    ax.set_xlabel(
        "Principal Component 1"
    )

    ax.set_ylabel(
        "Principal Component 2"
    )

    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # ----------------------------------------------
    # CLUSTER MEMBERSHIP TABLE
    # ----------------------------------------------

    st.subheader(
        "Sub-Category Demand Segments"
    )

    cluster_table = (
        clustering_data[
            [
                "Sub-Category",
                "Demand Segment",
                "Total_Sales",
                "Sales_Growth_Rate",
                "Sales_Volatility",
                "Average_Order_Value"
            ]
        ]
        .copy()
    )

    numerical_columns = [
        "Total_Sales",
        "Sales_Growth_Rate",
        "Sales_Volatility",
        "Average_Order_Value"
    ]

    cluster_table[
        numerical_columns
    ] = cluster_table[
        numerical_columns
    ].round(2)

    cluster_table = (
        cluster_table
        .sort_values(
            [
                "Demand Segment",
                "Sub-Category"
            ]
        )
    )

    st.dataframe(
        cluster_table,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # STOCKING STRATEGIES
    # ----------------------------------------------

    st.subheader(
        "Recommended Stocking Strategies"
    )

    st.markdown(
        """
        **High Value, High Volatility**  
        Maintain carefully controlled inventory and use frequent
        demand reviews. Avoid excessive safety stock because these
        products have high inventory value and unpredictable demand.

        **Low Volume, Stable Demand**  
        Use lean and regular replenishment with relatively low safety
        stock. Avoid overstocking products with slower inventory turnover.

        **High Volume, Established Demand**  
        Maintain higher product availability and adequate safety stock.
        These products should receive priority in inventory planning to
        reduce the risk of lost sales caused by stockouts.

        **Rapidly Growing Demand**  
        Increase inventory cautiously while monitoring demand frequently.
        Reorder levels should be reviewed regularly, and inventory capacity
        can be expanded gradually if the growth trend continues.
        """
    )