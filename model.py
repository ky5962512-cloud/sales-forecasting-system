
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def generate_sales_data():
    np.random.seed(42)

    dates = pd.date_range(
        start="2022-01-01",
        periods=48,
        freq="MS"
    )

    sales = []

    for i, date in enumerate(dates):
        seasonal = 1200 * np.sin(2 * np.pi * i / 12)
        trend = 250 * i
        noise = np.random.normal(0, 500)

        value = 10000 + trend + seasonal + noise
        sales.append(max(1000, value))

    return pd.DataFrame({
        "Date": dates,
        "Sales": np.round(sales, 2)
    })


def train_model(data):
    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    df["Month_Index"] = np.arange(len(df))
    df["Month"] = df["Date"].dt.month

    df["Sin_Month"] = np.sin(
        2 * np.pi * df["Month"] / 12
    )
    df["Cos_Month"] = np.cos(
        2 * np.pi * df["Month"] / 12
    )

    features = [
        "Month_Index",
        "Sin_Month",
        "Cos_Month"
    ]

    X = df[features]
    y = df["Sales"]

    split = int(len(df) * 0.8)

    if split < 2 or len(df) - split < 2:
        raise ValueError("Dataset must contain at least 10 rows.")

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    return model, metrics, df


def forecast_future(model, data, months=6):
    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    last_index = len(df) - 1
    last_date = df["Date"].iloc[-1]

    future_dates = pd.date_range(
        start=last_date + pd.offsets.MonthBegin(1),
        periods=months,
        freq="MS"
    )

    future = pd.DataFrame({
        "Date": future_dates
    })

    future["Month_Index"] = np.arange(
        last_index + 1,
        last_index + 1 + months
    )

    future["Month"] = future["Date"].dt.month

    future["Sin_Month"] = np.sin(
        2 * np.pi * future["Month"] / 12
    )

    future["Cos_Month"] = np.cos(
        2 * np.pi * future["Month"] / 12
    )

    features = [
        "Month_Index",
        "Sin_Month",
        "Cos_Month"
    ]

    future["Predicted_Sales"] = model.predict(
        future[features]
    )

    future["Predicted_Sales"] = future[
        "Predicted_Sales"
    ].clip(lower=0)

    return future[["Date", "Predicted_Sales"]]
