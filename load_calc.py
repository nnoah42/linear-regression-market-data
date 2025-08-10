import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("15m_data.csv", sep="\t")

df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime")
df.set_index("DateTime", inplace=True)

daily = df[["Close"]].resample("B").last()
daily['Return'] = daily['Close'].pct_change(fill_method=None)
daily.dropna(subset=["Return"], inplace=True)

daily['Lag1'] = daily['Return'].shift(1)
daily.dropna(inplace=True)

x = daily['Lag1'].tolist()
y = daily['Return'].tolist()

sum_x = 0
for i in x:
	sum_x += i
avg_x = sum_x / len(x)

sum_y = 0
for i in y:
	sum_y += i
avg_y = sum_y / len(y)

numerator = 0
denominator = 0
for i in range(len(x)):
	numerator += (x[i] - avg_x) * (y[i] - avg_y)
	denominator += (x[i] - avg_x) ** 2

beta_1 = numerator / denominator
beta_0 = avg_y - beta_1 * avg_x

print(beta_1, beta_0)

plt.figure(figsize=(10,6))

plt.scatter(x, y, alpha=0.5, label="Actual Data")

x_line = np.linspace(min(x), max(x), 100)
y_line = beta_0 + beta_1 * x_line
plt.plot(x_line, y_line, color='red', label="Regression Line")

plt.title("Return_t vs Return_(t-1)")
plt.xlabel("Lag1 Return (Previous Day)")
plt.ylabel("Current Day Return")
plt.legend()
plt.grid(True)
plt.show()