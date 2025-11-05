# World Top Companies - Financial Analysis using Predictive Analytics

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# Load datasets
dividend_df = pd.read_csv('Companies_ranked_by_Dividend_Yield.csv')
earnings_df = pd.read_csv('Companies_ranked_by_Earnings.csv')
pe_df = pd.read_csv('Companies_ranked_by_P_E_ratio.csv')
revenue_df = pd.read_csv('Companies_ranked_by_Revenue.csv')
marketcap_df = pd.read_csv('Companies_ranked_by_Market_Cap.csv')

# Clean missing data
for df in [dividend_df, earnings_df, pe_df, revenue_df, marketcap_df]:
    df.dropna(subset=['country', 'Symbol'], inplace=True)

# Merge datasets
merged_df = marketcap_df[['Name', 'marketcap']].merge(
    earnings_df[['Name', 'earnings_ttm']], on='Name'
).merge(
    revenue_df[['Name', 'revenue_ttm']], on='Name'
).merge(
    pe_df[['Name', 'pe_ratio_ttm']], on='Name'
).merge(
    dividend_df[['Name', 'dividend_yield_ttm']], on='Name'
)

print("\n✅ Data merged successfully!")
print(merged_df.head())

# Correlation matrix
correlation_matrix = merged_df.corr(numeric_only=True)
print("\n📊 Correlation Matrix:\n", correlation_matrix)

# Visualization: Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap of Financial Metrics")
plt.show()

# Predictive modeling
X = merged_df[['earnings_ttm', 'pe_ratio_ttm', 'dividend_yield_ttm']]
y = merged_df['revenue_ttm']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("\n📈 Linear Regression R²:", r2_score(y_test, y_pred_lr))
print("📉 Linear Regression MSE:", mean_squared_error(y_test, y_pred_lr))

# Random Forest Regression
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("\n🌲 Random Forest R²:", r2_score(y_test, y_pred_rf))
print("🌲 Random Forest MSE:", mean_squared_error(y_test, y_pred_rf))

# Visualization: Actual vs Predicted (Linear Regression)
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred_lr, color='blue', alpha=0.6)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Linear Regression - Actual vs Predicted Revenue")
plt.show()

# Visualization: Actual vs Predicted (Random Forest)
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred_rf, color='green', alpha=0.6)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Random Forest - Actual vs Predicted Revenue")
plt.show()

print("\n✅ Analysis complete! Check charts for visualization.")
