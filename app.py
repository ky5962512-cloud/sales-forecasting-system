
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from model import (
    generate_sales_data,
    train_model,
    forecast_future
)

st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecasting System")
st.markdown(
    "### Machine Learning Based Sales Prediction Dashboard"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Sales Analysis", "Forecasting", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.info("MCA Mini Project | Python & Machine Learning")

# Default demonstration dataset
if "sales_data" not in st.session_state:
    st.session_state.sales_data = generate_sales_data()

st.sidebar.subheader("Upload Sales Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        uploaded = pd.read_csv(uploaded_file)

        if not {"Date", "Sales"}.issubset(uploaded.columns):
            st.sidebar.error(
                "CSV must contain Date and Sales columns."
            )
        else:
            uploaded["Date"] = pd.to_datetime(
                uploaded["Date"], errors="coerce"
            )
            uploaded["Sales"] = pd.to_numeric(
                uploaded["Sales"], errors="coerce"
            )

            uploaded = uploaded.dropna(
                subset=["Date", "Sales"]
            )

            if len(uploaded) < 10:
                st.sidebar.error(
                    "Please upload at least 10 valid rows."
                )
            elif (uploaded["Sales"] < 0).any():
                st.sidebar.error(
                    "Sales values cannot be negative."
                )
            else:
                st.session_state.sales_data = (
                    uploaded[["Date", "Sales"]]
                    .sort_values("Date")
                    .reset_index(drop=True)
                )
                st.sidebar.success("Dataset uploaded!")

    except Exception as e:
        st.sidebar.error(f"Upload error: {e}")

data = st.session_state.sales_data

try:
    model, metrics, prepared_data = train_model(data)
    forecast = forecast_future(model, data, 6)
except Exception as e:
    st.error(f"Model error: {e}")
    st.stop()

total_sales = data["Sales"].sum()
average_sales = data["Sales"].mean()
highest_sales = data["Sales"].max()

if page == "Dashboard":

    st.subheader("Business Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Sales",
        f"₹{total_sales:,.0f}"
    )

    col2.metric(
        "Average Monthly Sales",
        f"₹{average_sales:,.0f}"
    )

    col3.metric(
        "Highest Monthly Sales",
        f"₹{highest_sales:,.0f}"
    )

    st.markdown("---")
    st.subheader("Historical Sales Trend")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        data["Date"],
        data["Sales"],
        color="royalblue",
        marker="o",
        label="Actual Sales"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales Amount (₹)")
    ax.set_title("Monthly Sales History")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    st.subheader("Future Sales Forecast")

    fig2, ax2 = plt.subplots(figsize=(12, 5))

    ax2.plot(
        forecast["Date"],
        forecast["Predicted_Sales"],
        color="green",
        marker="o",
        label="Predicted Sales"
    )

    ax2.set_title("Next 6 Months Sales Forecast")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Predicted Sales (₹)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    st.pyplot(fig2)

elif page == "Sales Analysis":

    st.subheader("Historical Sales Analysis")

    st.dataframe(data, use_container_width=True)

    st.subheader("Monthly Sales Bar Chart")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        data["Date"].dt.strftime("%b %Y"),
        data["Sales"],
        color="skyblue"
    )

    ax.set_ylabel("Sales Amount (₹)")
    ax.set_xlabel("Month")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    st.subheader("Dataset Statistics")
    st.write(data["Sales"].describe())

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Sales Dataset",
        csv,
        "sales_data.csv",
        "text/csv"
    )

elif page == "Forecasting":

    st.subheader("Machine Learning Forecast")

    st.write(
        "The Linear Regression model predicts sales "
        "for the next six months."
    )

    st.dataframe(
        forecast.style.format({
            "Predicted_Sales": "₹{:,.2f}"
        }),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        data["Date"],
        data["Sales"],
        label="Historical Sales",
        marker="o"
    )

    ax.plot(
        forecast["Date"],
        forecast["Predicted_Sales"],
        label="Forecasted Sales",
        marker="o",
        linestyle="--",
        color="green"
    )

    ax.set_title("Actual Sales vs Future Forecast")
    ax.set_ylabel("Sales (₹)")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

    forecast_csv = forecast.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Forecast",
        forecast_csv,
        "sales_forecast.csv",
        "text/csv"
    )

    st.markdown("---")
    st.subheader("Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{metrics['MAE']:,.2f}")
    c2.metric("RMSE", f"{metrics['RMSE']:,.2f}")
    c3.metric("R² Score", f"{metrics['R2']:.3f}")

    st.caption(
        "Metrics are calculated on the final 20% of "
        "historical observations using chronological splitting."
    )

elif page == "About Project":

    st.subheader("About Sales Forecasting System")

    st.write("""
    This project is developed as an MCA mini project.

    The main objective is to predict future sales
    using historical sales information and Machine Learning.

    Technologies Used:
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Streamlit

    Algorithm:
    Linear Regression

    Applications:
    - Business planning
    - Inventory management
    - Sales trend analysis
    - Revenue forecasting
    """)

    st.success(
        "Sales Forecasting System successfully loaded."
    )

st.markdown("---")
st.caption(
    "Sales Forecasting System | MCA Mini Project"
)
