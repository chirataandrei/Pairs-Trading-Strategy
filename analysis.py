import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# set a style
sns.set_theme(style="darkgrid")

# load the train data set
df = pd.read_csv("train_dataset.csv")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# 6a)
# count NaN values
nan_counts = df.isnull().sum()
print(f"Nan values:\n{nan_counts[nan_counts > 0]}\n")

# I use Linear Interpolation for Asset B Price
# I don't drop the data, because I lose the chronological continuity of the market
df["Asset_B_Price"] = df["Asset_B_Price"].interpolate(method="linear")
# for Z score, the first values lack history
df["Z_Score"] = df["Z_Score"].fillna(0)

# 6b)
# print data statistics
print(df[["Asset_A_Price", "Asset_B_Price", "Spread", "Z_Score"]].describe())
# I inspect the standard deviation of the spread and ensure no anomalous pricing

# prepare a large canvas for all the subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Data Analysis for Pairs Trading Arbitrage", fontsize=16)

# 6c)
# distribution of Z score (Histogram)
sns.histplot(df["Z_Score"], kde=True, ax=axes[0, 0], color="blue", bins=30)
axes[0, 0].set_title("Distribution of Z-Score")
axes[0, 0].axvline(2.0, color='red', linestyle='--', label='SELL Threshold')
axes[0, 0].axvline(-2.0, color='green', linestyle='--', label='BUY Threshold')
axes[0, 0].legend()
# Z-Score needs to look like a bell

# Countplot for categorical variables
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Trade_Signal", hue="Trade_Signal", palette="Set2", legend=False)
plt.title("Distribution of Trading Signals")
# here I demonstrate the class imbalance in the dataset

# 6d)
# Outlier Detection (Boxplot)
sns.boxplot(x=df["Spread"], ax=axes[1, 0], color="orange")
axes[1, 0].set_title("Boxplot Spread")
# the black dots outside the plot are not data errors
# these outliers represent the exact market distortions

# 6e)
# Correlation Matrix
# select only numeric data
numeric_df = df.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=axes[0, 1])
axes[0, 1].set_title("Correlation Matrix")
axes[0, 1].tick_params(axis='x', rotation=45)
# Asset A and Asset B must have a strong positive correlation

# 6f)
# relationship with Target Variable (Scatter Plot)
sns.scatterplot(data=df, x="Spread", y="Z_Score", hue="Trade_Signal",
                palette={"HOLD": "grey", "BUY_A_SELL_B": "green", "SELL_A_BUY_B": "red"},
                ax=axes[1, 1])
# it visually confirms that trading signals are triggered only when the Spread and Z-Score
# simultaneously reach extreme values

fig.subplots_adjust(top=0.90, hspace=0.55, wspace=0.40)
plt.show()