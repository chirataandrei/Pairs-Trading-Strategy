import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# generate same random data
np.random.seed(42)

# size of the columns
n_rows = 60000
# create timestamps column
timestamps = pd.date_range(start="2026-05-20 09:30:00", periods=n_rows, freq="s")

# generate the price for asset A using a Random Walk
asset_a = np.random.normal(loc=0, scale=0.1, size=n_rows)
# starting at $100 and add/subtract small noise every second
price_a = 100 + np.cumsum(asset_a)

# generate the price for asset B correlated with asset a
asset_b = np.random.normal(loc=0, scale=0.3, size=n_rows)
# 0.85 is the theoretical correlation coefficient
price_b = (price_a * 0.85) + asset_b

# make the dataframe
df = pd.DataFrame({
    "Timestamp": timestamps,
    "Asset_A_Price": np.round(price_a, 2),
    "Asset_B_Price": np.round(price_b, 2),
    # generate random trading volume
    "Volume_Traded": np.random.randint(100, 5000, size=n_rows)
})

# calculate the spread
df["Spread"] = df["Asset_A_Price"] - df["Asset_B_Price"]

# select randomly 4% of the rows and inject NaN for Asset B's price (for 6a)
nan_indices = np.random.choice(df.index, size=int(n_rows * 0.04), replace=False)
df.loc[nan_indices, "Asset_B_Price"] = np.nan

# display the first 5 rows
print(df.head())

# calculate the Z score on a window of size 50
window = 50
rolling_mean = df["Spread"].rolling(window=window).mean()
rolling_std = df["Spread"].rolling(window=window).std()
df["Z_Score"] = np.round((df["Spread"] - rolling_mean) / rolling_std, 2)

# classic conditions to represent the volatility of the market
conditions = [
    (df["Z_Score"] < -2.0),
    (df["Z_Score"] > 2.0)
]

choices = ["BUY_A_SELL_B", "SELL_A_BUY_B"]
# if the Z score is between -2.0 and 2.0, then HOLD
df["Trade_Signal"] = np.select(conditions, choices, default="HOLD")

# for top 20% with the largest volume, set HIGH VOLATILITY
vol_threshold = df["Volume_Traded"].quantile(0.8)
df["Market_Regime"] = np.where(df["Volume_Traded"] > vol_threshold, "HIGH_VOLATILITY", "NORMAL")

# split the data
df_train, df_test = train_test_split(df, train_size=50000, test_size=10000, shuffle=False)

# export in csv files
df_train.to_csv("train_dataset.csv", index=False)
df_test.to_csv("test_dataset.csv", index=False)

print(df_train["Trade_Signal"].value_counts())