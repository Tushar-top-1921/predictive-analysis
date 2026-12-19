"""
Predictive Analytics Using Historical Data
Forecast future monthly sales with regression models (time-series features).

Steps:
 1. Create / load historical data (replace generator with your own CSV if you have one)
 2. Clean and preprocess (missing values, outliers)
 3. Feature engineering (time index, month, lags, rolling means)
 4. Time-based train/test split (never shuffle time series)
 5. Train: Naive baseline, Linear Regression, Ridge, Random Forest, Gradient Boosting
 6. Evaluate (MAE, RMSE, MAPE, R2) and visualise predictions
 7. Forecast the next 12 months
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(OUT, "charts")
os.makedirs(CHARTS, exist_ok=True)
sns.set_theme(style="whitegrid")
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 1. DATA
def make_data():
    """8 years of monthly sales (2019-2026): trend + yearly seasonality + festive spike + noise."""
    dates = pd.date_range("2019-01-01", "2026-12-01", freq="MS")
    t = np.arange(len(dates))
    trend = 1000 + 12 * t
    season = 150 * np.sin(2 * np.pi * (dates.month - 3) / 12)
    festive = np.where(dates.month.isin([10, 11, 12]), 220, 0)
    covid_dip = np.where((dates >= "2020-04-01") & (dates <= "2020-08-01"), -300, 0)
    noise = rng.normal(0, 45, len(dates))
    sales = trend + season + festive + covid_dip + noise
    df = pd.DataFrame({"Date": dates, "Sales": sales.round(1)})
    df.loc[rng.choice(len(df), 3, replace=False), "Sales"] = np.nan      # missing values
    df.loc[rng.choice(len(df), 1), "Sales"] *= 3                          # an outlier
    return df

df = make_data()
print("Raw shape:", df.shape, "| missing:", int(df["Sales"].isna().sum()))

# ---------------------------------------------------------------- 2. CLEAN
df = df.set_index("Date")
# Outliers: compare each point with a centred rolling median of its neighbours (trend-aware).
roll_med = df["Sales"].rolling(7, center=True, min_periods=3).median()
dev = df["Sales"] - roll_med
outliers = dev.abs() > 4 * dev.std()
print("Outliers replaced:", int(outliers.sum()))
df.loc[outliers, "Sales"] = np.nan
df["Sales"] = df["Sales"].interpolate(method="linear")   # fill gaps using neighbours

# EDA: series + decomposition (manual: trend via 12-month rolling mean)
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(df.index, df["Sales"], label="Sales"); ax[0].plot(df["Sales"].rolling(12).mean(), label="12-month trend", lw=2)
ax[0].set_title("Monthly sales history"); ax[0].legend()
seasonal = df["Sales"] - df["Sales"].rolling(12, center=True).mean()
ax[1].plot(seasonal, color="#16a34a"); ax[1].axhline(0, color="k", lw=.5)
ax[1].set_title("Seasonal + noise component (sales minus trend)")
plt.tight_layout(); plt.savefig(f"{CHARTS}/01_history_trend_seasonality.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 3. FEATURES
def build_features(d):
    f = pd.DataFrame(index=d.index)
    f["t"] = np.arange(len(d))
    f["month_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    f["is_festive"] = d.index.month.isin([10, 11, 12]).astype(int)
    for lag in (1, 2, 3, 12):
        f[f"lag_{lag}"] = d["Sales"].shift(lag)
    f["roll_3"] = d["Sales"].shift(1).rolling(3).mean()
    f["roll_12"] = d["Sales"].shift(1).rolling(12).mean()
    return f

feat = build_features(df)
data = feat.join(df["Sales"]).dropna()
X, y = data.drop(columns="Sales"), data["Sales"]

# ---------------------------------------------------------------- 4. SPLIT (time based)
split = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Train: {X_train.index.min():%b %Y} - {X_train.index.max():%b %Y} ({len(X_train)})")
print(f"Test : {X_test.index.min():%b %Y} - {X_test.index.max():%b %Y} ({len(X_test)})")

# ---------------------------------------------------------------- 5. MODELS
models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=0),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=0),
}

def metrics(true, pred):
    return {
        "MAE": mean_absolute_error(true, pred),
        "RMSE": np.sqrt(mean_squared_error(true, pred)),
        "MAPE_%": np.mean(np.abs((true - pred) / true)) * 100,
        "R2": r2_score(true, pred),
    }

results, preds = {}, {}
naive = X_test["lag_12"]   # same month last year
results["Seasonal naive (baseline)"] = metrics(y_test, naive); preds["Seasonal naive (baseline)"] = naive
for name, m in models.items():
    m.fit(X_train, y_train)
    p = pd.Series(m.predict(X_test), index=y_test.index)
    preds[name] = p
    results[name] = metrics(y_test, p)

res = pd.DataFrame(results).T.round(2).sort_values("RMSE")
print("\nModel comparison (test set):\n", res)
best_name = res.drop(index="Seasonal naive (baseline)").index[0]
print("\nBest model:", best_name)

# ---------------------------------------------------------------- 6. VISUALS
plt.figure(figsize=(12, 5))
plt.plot(y.index, y, color="grey", alpha=.6, label="Actual")
plt.axvline(y_test.index[0], color="k", ls="--", lw=1); plt.text(y_test.index[0], y.min(), " test period", va="bottom")
for name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
    plt.plot(preds[name].index, preds[name], label=name)
plt.title("Actual vs predicted sales (test period)"); plt.legend(); plt.tight_layout()
plt.savefig(f"{CHARTS}/02_actual_vs_predicted.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
res.drop(index="Seasonal naive (baseline)")[["MAE", "RMSE"]].plot.bar(ax=ax[0], rot=20)
ax[0].set_title("Error comparison (lower is better)")
res["MAPE_%"].plot.bar(ax=ax[1], color="#f59e0b", rot=20); ax[1].set_title("MAPE % (lower is better)")
plt.tight_layout(); plt.savefig(f"{CHARTS}/03_model_comparison.png", dpi=130); plt.close()

best_model = models[best_name]
resid = y_test - preds[best_name]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(resid.index, resid, "o-"); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title(f"Residuals - {best_name}")
sns.histplot(resid, kde=True, ax=ax[1]); ax[1].set_title("Residual distribution")
plt.tight_layout(); plt.savefig(f"{CHARTS}/04_residuals.png", dpi=130); plt.close()

if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=X.columns).sort_values()
    plt.figure(figsize=(7, 5)); imp.plot.barh(color="#2563eb"); plt.title(f"Feature importance - {best_name}")
    plt.tight_layout(); plt.savefig(f"{CHARTS}/05_feature_importance.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 7. FORECAST NEXT 12 MONTHS
# Refit best model on all data, then predict recursively (feed each prediction back as a lag).
best_model.fit(X, y)
hist = df[["Sales"]].copy()
future_rows = []
for step in range(12):
    next_date = hist.index[-1] + pd.offsets.MonthBegin(1)
    hist.loc[next_date] = np.nan
    f = build_features(hist).iloc[[-1]].drop(columns=[]).ffill()
    f = f[X.columns]
    pred = float(best_model.predict(f)[0])
    hist.loc[next_date, "Sales"] = pred
    future_rows.append((next_date, pred))
forecast = pd.DataFrame(future_rows, columns=["Date", "Forecast_Sales"]).set_index("Date").round(1)
print("\nForecast Jan-Dec 2027:\n", forecast)

plt.figure(figsize=(12, 5))
plt.plot(df.index[-48:], df["Sales"].iloc[-48:], label="History (last 4 yrs)")
plt.plot(forecast.index, forecast["Forecast_Sales"], "o-", color="#dc2626", label="Forecast 2027")
plt.title(f"12-month sales forecast ({best_name})"); plt.legend(); plt.tight_layout()
plt.savefig(f"{CHARTS}/06_forecast_2027.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 8. SAVE
res.to_csv(os.path.join(OUT, "model_comparison.csv"))
forecast.to_csv(os.path.join(OUT, "forecast_2027.csv"))
df.to_csv(os.path.join(OUT, "sales_cleaned.csv"))
print("\nSaved CSVs and charts.")
