import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.metrics import r2_score


# Load dataset
data = pd.read_csv("data/houses.csv")

# Features and target
X = data.drop("price", axis=1)
y = data["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)
print("R² Score:", r2)


print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)

print("\nActual vs Predicted Prices:")
for actual, predicted in zip(y_test.values, predictions):
    print(f"Actual: {actual}, Predicted: {int(predicted)}")

print("\nPrediction Errors:")
for actual, predicted in zip(y_test.values, predictions):
    error = actual - predicted
    print(f"Actual: {actual}, Predicted: {int(predicted)}, Error: {int(error)}")

# Feature importance (Linear Regression coefficients)
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

# Sort by absolute importance
feature_importance["Abs_Coefficient"] = feature_importance["Coefficient"].abs()
feature_importance = feature_importance.sort_values(
    by="Abs_Coefficient", ascending=False
)

print("\nFeature Importance:")
print(feature_importance[["Feature", "Coefficient"]])
