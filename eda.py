import matplotlib.pyplot as plt

def plot_eda(df):
    plt.figure(figsize=(10,5))
    plt.plot(df["Close"], label="Closing Price")
    plt.title("Stock Price Trend Analysis")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

def rolling_mean(df, window=30):
    plt.figure(figsize=(10,5))
    plt.plot(df["Close"], label="Original")
    plt.plot(df["Close"].rolling(window).mean(), label="Rolling Mean")
    plt.legend()
    plt.title("Rolling Mean Analysis")
    plt.show()
