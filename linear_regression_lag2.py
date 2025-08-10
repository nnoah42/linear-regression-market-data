import numpy as np
import matplotlib.pyplot as plt
import use_these_splits as us

train = us.train.copy()
test = us.test.copy()

train["Lag1"] = train["Return"].shift(1)
train["Lag2"] = train["Return"].shift(2)
test["Lag1"] = test["Return"].shift(1)
test["Lag2"] = test["Return"].shift(2)

train.dropna(inplace=True)
test.dropna(inplace=True)

X_train = train[["Lag1", "Lag2"]].values
X_train = np.column_stack((np.ones(len(X_train)), X_train))
y_train = train["Return"].values

beta = np.linalg.inv(X_train.T @ X_train) @ (X_train.T @ y_train)

X_test = test[["Lag1", "Lag2"]].values
X_test = np.column_stack((np.ones(len(X_test)), X_test))
y_test = test["Return"].values

predictions = X_test @ beta

plt.figure(figsize=(10, 6))
plt.plot(test.index, y_test, label="Actual", linewidth=2)
plt.plot(test.index, predictions, label="Predicted", linewidth=2)
plt.title("Actual vs Predicted Returns (Lag1 + Lag2 Linear Regression)")
plt.xlabel("Date")
plt.ylabel("Return")
plt.legend()
plt.grid(True)
plt.tight_layout()
#plt.show()

#evaluate predictions
error = []
for i in range(len(predictions)):
	diff = abs(predictions[i] - y_test[i])
	error.append(diff)

total_error = 0
for i in error:
	total_error += i
print(f"Lag 2 Total Error: {total_error}")

mae = total_error / len(predictions)
print(f"Lag 2 MAE: {mae}")