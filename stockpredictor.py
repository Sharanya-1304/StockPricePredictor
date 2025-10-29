import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


print("Fetching stock data...")
data = yf.download("AAPL", start="2015-01-01", end="2025-01-01")


data = data[['Open', 'High', 'Low', 'Close', 'Volume']]
data['Target'] = data['Close'].shift(-1)  
data.dropna(inplace=True)


X = data[['Open', 'High', 'Low', 'Volume']]
y = data['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


predictions = model.predict(X_test)


mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\nModel Evaluation:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

 
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label='Actual Price', color='blue')
plt.plot(predictions, label='Predicted Price', color='red')
plt.title("Actual vs Predicted Stock Prices (AAPL)")
plt.xlabel("Days")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()


print("\nExample Prediction:")
latest = np.array([data.iloc[-1][['Open', 'High', 'Low', 'Volume']]])
future_price = model.predict(latest)
print(f"Predicted Next Close Price: ${future_price[0]:.2f}")
