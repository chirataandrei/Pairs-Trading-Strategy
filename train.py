import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# load the data
train_df = pd.read_csv("train_dataset.csv")
test_df = pd.read_csv("test_dataset.csv")

# I use the methods which I explained in analysis.py for NaN values
for df in [train_df, test_df]:
    df["Asset_B_Price"] = df["Asset_B_Price"].interpolate(method="linear")
    df["Z_Score"] = df["Z_Score"].fillna(0)

# define features(X) and target(Y)
features = ["Asset_A_Price", "Asset_B_Price", "Spread", "Volume_Traded"]

X_train = train_df[features]
y_train = train_df["Trade_Signal"]

X_test = test_df[features]
y_test = test_df["Trade_Signal"]

# train the model using Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

# evaluate the model
y_predict = model.predict(X_test)

# report Classification Metrics (Accuracy, Precision, Recall, F1-Score)
print("\nClassification Report:")
print(classification_report(y_test, y_predict, zero_division=0))

# generate and visualize the Confusion Matrix
cm = confusion_matrix(y_test, y_predict, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - Pairs Trading Strategy")
plt.grid(False)
plt.show()