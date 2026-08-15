# Quantitative Pairs Trading Strategy: Market Simulation & ML Signal Prediction

## 📌 Project Overview
This project implements an end-to-end Machine Learning pipeline for a **Pairs Trading (Statistical Arbitrage)** strategy. It encompasses synthetic high-frequency market data generation, complex Exploratory Data Analysis (EDA), and the training of a predictive model to identify transient market inefficiencies.

* **Problem Type:** Multi-class Classification.
* **Objective:** Predict actionable trading signals (`BUY_A_SELL_B`, `SELL_A_BUY_B`, `HOLD`) based on the statistical divergence (Spread and Z-Score) of two co-integrated financial assets.

---

## 📊 1. The Dataset (Synthetic Generation)
In quantitative finance, algorithms must be stress-tested against vast amounts of data. Since historical tick-data is proprietary, this project generates a robust **synthetic dataset** that accurately emulates market microstructures. 

* **Data Size:** 60,000 instances (representing seconds of market time).
* **Train/Test Split:** 50,000 rows (Train) / 10,000 rows (Test). *Crucially, the split is strictly chronological (`shuffle=False`) to prevent look-ahead bias and data leakage.*
* **Feature Engineering:** The dataset contains 8 distinct columns utilizing various data types (datetime, floats, integers, categorical strings):
  1. `Timestamp`: Sequential time increments.
  2. `Asset_A_Price`: Generated using a Random Walk model (Gaussian noise).
  3. `Asset_B_Price`: Co-integrated with Asset A (correlation coefficient of 0.85) + independent noise.
  4. `Volume_Traded`: Randomly generated market volume.
  5. `Spread`: Absolute difference between the two assets.
  6. `Z_Score`: 50-second rolling window normalization of the spread.
  7. `Market_Regime`: Categorical feature marking the top 20% volume as `HIGH_VOLATILITY`.
  8. `Trade_Signal`: **Target Variable** (Classification labels triggered at Z-Score thresholds of -2.0 and 2.0).

---

## 🔍 2. Exploratory Data Analysis (EDA)
A comprehensive EDA was performed to validate the mathematical assumptions of the generated market (see `analysis.py`).

* **a) Missing Values Handling:** Simulated API feed dropouts by injecting `NaN` values into 4% of Asset B's prices. Handled via **Linear Interpolation** to preserve the chronological continuity of the time-series (dropping rows would destroy the rolling window logic).
* **b) Descriptive Statistics:** Analyzed standard deviations to ensure pricing didn't exhibit unrecoverable anomalous behavior.
* **c) Distributions:** Histogram of the Z-Score demonstrates a perfect Normal (Gaussian) Distribution, validating the mean-reversion hypothesis. Countplots reveal extreme **Class Imbalance** (95% of the time, the market is efficient, resulting in a `HOLD` signal).
* **d) Outlier Detection:** Spread boxplots were generated. In this context, mathematical outliers (points outside the IQR whiskers) are strictly preserved, as they represent the exact market distortions the strategy aims to exploit.
* **e) Correlation Analysis:** Heatmaps confirm the hardcoded ~0.85 positive correlation between the assets, proving the fundamental co-integration thesis.
* **f) Target Relationships:** Scatter plots (Z-Score vs Spread colored by Trade Signal) visually prove that the target classes are linearly separable at extreme thresholds, making the data highly learnable for ML models.

---

## 🤖 3. Machine Learning Architecture
To predict the trading signals on unseen data, a **Random Forest Classifier** was utilized (see `train.py`).

* **Handling Class Imbalance:** The model was instantiated with `class_weight="balanced"`. This architectural decision penalizes the model for missing the rare minority classes (`BUY` and `SELL`), preventing it from lazily predicting `HOLD` 100% of the time.
* **Evaluation Metrics:**
  * **Precision:** Achieved ~70% on active trading signals, demonstrating a conservative system that avoids false alarms (crucial for minimizing transaction costs).
  * **Recall:** Captured ~60% of true market anomalies. In algorithmic trading, a lower recall combined with high precision acts as a risk-management buffer.
  * **F1-Score:** Approximates 0.64 for actionable signals, proving the model successfully learned the market structure rather than guessing.
* **Visual Performance:** The generated **Confusion Matrix** shows exactly 0 critical errors (the model never confused a BUY opportunity for a SELL, completely protecting the simulated portfolio from catastrophic directional losses).

---

## 🖥️ 4. Interactive Web Interface (`app.py`)
To bridge the gap between backend ML engineering and front-end usability, the project includes a live trading dashboard built with **Streamlit**. This interface allows users to input real-time market conditions and receive instant, probability-backed algorithmic decisions.

* **Live Inference Engine:** Users can manually input `Asset A Price`, `Asset B Price`, and `Volume Traded` via a sidebar panel. The `Spread` is calculated dynamically to prevent contradictory inputs.
* **Low-Latency Caching:** The Random Forest model and dataset preprocessing logic are cached in memory (`@st.cache_resource`) upon the first load. This eliminates the need to retrain the model for subsequent predictions, simulating the fast execution required in quantitative trading.
* **Actionable Output & Confidence:** The dashboard outputs the predicted `Trade_Signal` (color-coded for urgency) alongside a detailed breakdown of the model's confidence (probabilities for `BUY`, `SELL`, and `HOLD`).
* **Historical Performance Context:** A static Confusion Matrix evaluated on the 10,000-row test set is permanently rendered alongside the live prediction. This provides the end-user (or trader) with an immediate visual reference of the algorithm's historical reliability and specific bias tendencies.

---

## 🚀 5. How to Run
1. Run `python main.py` to generate the synthetic market data and output `train_dataset.csv` and `test_dataset.csv`.
2. Run `python analysis.py` to generate the 4-panel Quant Dashboard and the Class Imbalance plot.
3. Run `python train.py` to train the model, evaluate unseen data, and view the Classification Report & Confusion Matrix in the console.
4. **Run `streamlit run app.py`** to launch the interactive web dashboard in your local browser and test the model against live manual inputs.