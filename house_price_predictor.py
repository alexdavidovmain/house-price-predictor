import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
print("Loading data...")
data = fetch_california_housing(as_frame=True)
df = data.frame

print(f"Dataset shape: {df.shape}")
print(df.head())

# Split features and target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train two models
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
print("Linear Regression trained...")

rf.fit(X_train, y_train)
print("Random Forest trained...")

# Evaluate
lr_preds = lr.predict(X_test)
rf_preds = rf.predict(X_test)

print("\n--- Results ---")
print(f"Linear Regression  | MAE: {mean_absolute_error(y_test, lr_preds):.4f} | R²: {r2_score(y_test, lr_preds):.4f}")
print(f"Random Forest      | MAE: {mean_absolute_error(y_test, rf_preds):.4f} | R²: {r2_score(y_test, rf_preds):.4f}")

# Plot: Actual vs Predicted (Random Forest)
plt.figure(figsize=(8, 5))
plt.scatter(y_test, rf_preds, alpha=0.3, color="#c8f060", edgecolors="#333", linewidths=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest: Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("prediction_plot.png")
plt.show()
print("Plot saved as prediction_plot.png")

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 4))
sns.barplot(x=importances.values, y=importances.index, color="#c8f060")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()
print("Feature importance plot saved.")