import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

ticker = 'AAPL'  
data = yf.download(ticker, start='2015-01-01', end='2024-12-31')

data = data[['Close']]
data = data.dropna()
data['Days'] = np.arange(len(data))

X = data[['Days']]  
y = data['Close']   

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

plt.figure(figsize=(12, 6))
plt.scatter(X, y, color='blue', label='Actual Prices', alpha=0.5)
plt.plot(X, model.predict(X), color='red', linewidth=2, label='Predicted Line')
plt.title(f'{ticker} Stock Price Prediction using Linear Regression')
plt.xlabel('Days since start')
plt.ylabel('Closing Price ($)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
