print("Starting Assignment 1: Linear Regression...")
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 1. Load Housing dataset
print("Loading California Housing dataset...")
housing = fetch_california_housing(as_frame=True)
df = housing.frame

X = df.drop(columns=['MedHouseVal'])
y = df['MedHouseVal']  # Median house value in $100,000s

# 2. Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict house prices
y_pred = model.predict(X_test)

# 5. Evaluate model
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"\nR² Score : {r2:.4f}")
print(f"MSE      : {mse:.4f}")

# Preview first 5 actual vs predicted prices
results = pd.DataFrame({'Actual': y_test.values[:5], 'Predicted': y_pred[:5]})
print("\n--- First 5 Predictions (in $100,000s) ---")
print(results)
