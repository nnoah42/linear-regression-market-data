import pandas as pd

df = pd.read_csv("15m_data.csv", sep="\t")
df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime")
df.set_index("DateTime", inplace=True)
daily = df[["Close"]].resample("B").last()
daily['Return'] = daily['Close'].pct_change(fill_method=None)
daily.dropna(subset=["Return"], inplace=True)

split_index = int(len(daily) * .70)
train = daily.iloc[:split_index].copy()
test = daily.iloc[split_index:].copy()