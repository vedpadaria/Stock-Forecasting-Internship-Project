import pandas as pd

def load_stock_data():
    df = pd.read_csv("SPX.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    df = df.sort_index()

    # Explicitly set business-day frequency
    df = df.asfreq("B")

    # Forward-fill missing market days
    df["Close"] = df["Close"].fillna(method="ffill")

    return df
