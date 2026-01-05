import pandas as pd # type: ignore
from statsmodels.tsa.arima.model import ARIMA # type: ignore
from statsmodels.tsa.statespace.sarimax import SARIMAX # type: ignore
from prophet import Prophet # type: ignore

# ---------- ARIMA ----------
def arima_model(df, steps=30):
    model = ARIMA(df["Close"], order=(5, 1, 2))
    fitted = model.fit()
    forecast = fitted.forecast(steps=steps)
    dates = pd.date_range(df.index[-1], periods=steps+1, freq="B")[1:]
    return dates, forecast

# ---------- SARIMA ----------
def sarima_model(df, steps=30):
    model = SARIMAX(
        df["Close"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted = model.fit(disp=False)
    forecast = fitted.forecast(steps=steps)
    dates = pd.date_range(df.index[-1], periods=steps+1, freq="B")[1:]
    return dates, forecast

# ---------- PROPHET ----------
def prophet_model(df, steps=30):
    temp = df.reset_index()[["Date", "Close"]]
    temp.columns = ["ds", "y"]
    model = Prophet()
    model.fit(temp)
    future = model.make_future_dataframe(periods=steps)
    forecast = model.predict(future)
    return forecast.tail(steps)[["ds", "yhat"]]
