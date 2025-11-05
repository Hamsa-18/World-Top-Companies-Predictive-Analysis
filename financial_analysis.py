# -------------------------------------------------------
# WORLD TOP COMPANIES: FINANCIAL ANALYSIS USING PREDICTIVE ANALYTICS
# -------------------------------------------------------
# Author: Hamsa B V
# Department of CSE, 2024–25
# -------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------------------------
# STEP 1: DATA COLLECTION
# -------------------------------------------------------

# Load all datasets
dividend_df = pd.read_csv("Companies_ranked_by_Dividend_Yield.csv")
earnings_df = pd.read_csv("Companies_ranked_by_Earnings.csv")
pe_ratio_df = pd.read_csv("Companies_ranked_by_P_E_ratio.csv")
revenue_df = pd.read_csv("Companies_ranked_by_Revenue.csv")
marketcap_df = pd.read_csv("Companies_ranked_by_Market_Cap.csv")

# Display basic info
print("✅ Datasets loaded successfully!\n")
for name, df in {
    "Dividend": dividend_df,
    "Earnings": earnings_df,
    "P/E Ratio": pe_ratio_df,
    "Revenue": revenue_df,
    "Market Cap": marketcap_df,
}.items():
    print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns")

# -------------------------------------------------------
# STEP 2: DATA CLEANING & PREPROCESSING
# -------------------------------------------------------

dataframes = [dividend_df, earnings_df, pe_ratio_df, revenue_df, marketcap_df]

for df in dataframes:
    df.dropna(subset=["country", "Symbol"], inplace=True)

# Merge into one master DataFrame
merged_df = (
    marketcap_df[["Name", "marketcap"]]
    .merge(earnings_df[["Name", "earnings_ttm"]], on="Name")
    .merge(revenue_df[["Name", "revenue_ttm"]], on="Name")
    .merge(pe_ratio_df[["Name", "pe_ratio_ttm"]], on="Name")
    .merge(dividend_df[["Name", "dividend_yield_ttm"]], on="Name")
)

print("\n✅ Data merged successfully! Total rows:", merged_df.shape[0])
print("\nFirst five rows:\n", merged_df.head())

# Create additional derived metric: Expenses
merged_df["expenses"] = merged_df["revenue_ttm"] - merged_df["earnings_ttm"]

# -------------------------------------------------------
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# -------------------------------------------------------

financial_columns = [
    "marketcap",
    "earnings_ttm",
    "revenue_ttm",
    "pe_ratio_ttm",
    "dividend_yield_ttm",
]

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(merged_df[financial_columns].corr(), annot=True, cmap="Blues")
plt.title("Correlation Heatmap of Financial Metrics")
plt.show()

# Bar chart – Top 10 by Market Cap
top10_marketcap = merged_df.nlargest(10, "marketcap")
plt.figure(figsize=(10, 5))
sns.barplot(x="Name", y="marketcap", data=top10_marketcap, palette="crest")
plt.title("Top 10 Companies by Market Capitalization")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Scatter plot – Market Cap vs Earnings
sns.scatterplot(
    data=merged_df,
    x="earnings_ttm",
    y="marketcap",
    hue="pe_ratio_ttm",
    palette="coolwarm",
)
plt.title("Market Capitalization vs Earnings (Colored by P/E Ratio)")
plt.xlabel("Earnings (TTM)")
plt.ylabel("Market Cap")
plt.show()

# Pie Chart – Top 10 by Revenue
top10_revenue = merged_df.nlargest(10, "revenue_ttm")
fig = px.pie(
    top10_revenue,
    values="revenue_ttm",
    names="Name",
    title="Revenue Distribution (Top 10 Companies)",
)
fig.show()

# -------------------------------------------------------
# STEP 4: PREDICTIVE MODELING
# -------------------------------------------------------

# Prepare data
X = merged_df[["expenses", "earnings_ttm", "pe_ratio_ttm", "dividend_yield_ttm"]]
y = merged_df["revenue_ttm"]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----- Linear Regression -----
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\n🔹 LINEAR REGRESSION RESULTS:")
print("R² Score:", r2_score(y_test, y_pred_lr))
print("MSE:", mean_squared_error(y_test, y_pred_lr))

plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=y_pred_lr)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Linear Regression: Actual vs Predicted Revenue")
plt.show()

# ----- Random Forest Regression -----
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\n🔹 RANDOM FOREST REGRESSION RESULTS:")
print("R² Score:", r2_score(y_test, y_pred_rf))
print("MSE:", mean_squared_error(y_test, y_pred_rf))

plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=y_pred_rf)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Random Forest Regression: Actual vs Predicted Revenue")
plt.show()

# -------------------------------------------------------
# STEP 5: SUMMARY
# -------------------------------------------------------
print("\n✅ Analysis Complete!")
print("Linear Regression R²:", round(r2_score(y_test, y_pred_lr), 3))
print("Random Forest R²:", round(r2_score(y_test, y_pred_rf), 3))
print("\nVisualizations and models generated successfully.")
