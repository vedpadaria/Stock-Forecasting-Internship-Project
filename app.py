import warnings
warnings.filterwarnings("ignore")   # suppress harmless warnings

import matplotlib
matplotlib.use("Agg")               # non-GUI backend (VERY IMPORTANT)

from flask import Flask, render_template, request
import matplotlib.pyplot as plt
import data_loader
import forecasting


app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    df = data_loader.load_stock_data()
    model_name = request.form.get("model", "ARIMA")

    plt.figure(figsize=(10, 5))
    plt.plot(df["Close"].tail(100), label="Actual Price")

    if model_name == "ARIMA":
        d, f = forecasting.arima_model(df)
        plt.plot(d, f, label="ARIMA Forecast")

    elif model_name == "SARIMA":
        d, f = forecasting.sarima_model(df)
        plt.plot(d, f, label="SARIMA Forecast")

    elif model_name == "PROPHET":
        f = forecasting.prophet_model(df)
        plt.plot(f["ds"], f["yhat"], label="Prophet Forecast")

    plt.title("Stock Market Price Forecasting")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig("static/forecast.png")
    plt.close()

    return render_template("index.html", model=model_name)

if __name__ == "__main__":
    app.run(debug=True)
