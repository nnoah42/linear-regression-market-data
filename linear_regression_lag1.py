import matplotlib.pyplot as plt
import use_these_splits as us

train = us.train
test = us.test

train["Lag1"] = train["Return"].shift(1)
train["Lag2"] = train["Return"].shift(2)
test["Lag1"] = test["Return"].shift(1)
test["Lag2"] = test["Return"].shift(2)
train.dropna(inplace=True)
test.dropna(inplace=True)
x_train = train["Lag1"].tolist()
y_train = train['Return'].tolist()

avg_x = sum(x_train) / len(x_train)
avg_y = sum(y_train) / len(y_train)

numerator = sum((x - avg_x) * (y - avg_y) for x, y in zip(x_train, y_train))
denominator = sum((x - avg_x) ** 2 for x in x_train)

beta_1 = numerator / denominator
beta_0 = avg_y - beta_1 * avg_x

#make predicitons
x_test = test['Lag1'].tolist()
y_test = test["Return"].tolist()
predictions = [beta_0 + beta_1 * x for x in x_test]

plt.figure(figsize=(10,6))
plt.plot(test.index,y_test,label="Actual")
plt.plot(test.index,predictions,label="Predicted")
plt.title("Actual vs Predicted Returns")
plt.ylabel("Return")
plt.legend()
#plt.show()

#evaluate predictions
error = []
for i in range(len(predictions)):
	diff = abs(predictions[i] - y_test[i])
	error.append(diff)

total_error = 0
for i in error:
	total_error += i
print(f"Lag 1 Total Error: {total_error}")

mae = total_error / len(predictions)
print(f"Lag 1 MAE: {mae}")
# 6.0798