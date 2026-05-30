import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# page configuration
st.set_page_config(page_title="Pairs Trading ML Predictor", layout="wide")
st.title("HFT Pairs Trading - Prediction Model")
st.markdown(
    "This application takes the input market data and uses a Random Forest model to predict the optimal trading signal.")


# train model
@st.cache_resource
def load_and_train_model():
    # load data
    train_df = pd.read_csv("train_dataset.csv")
    test_df = pd.read_csv("test_dataset.csv")

    for df in [train_df, test_df]:
        df["Asset_B_Price"] = df["Asset_B_Price"].interpolate(method="linear")
        df["Z_Score"] = df["Z_Score"].fillna(0)

    features = ["Asset_A_Price", "Asset_B_Price", "Spread", "Volume_Traded"]
    X_train = train_df[features]
    y_train = train_df["Trade_Signal"]
    X_test = test_df[features]
    y_test = test_df["Trade_Signal"]

    # train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)

    return model, X_test, y_test, features


model, X_test, y_test, features = load_and_train_model()

# data input
st.sidebar.header("Input Parameters (Live Data)")

# input fields for numerical variables
input_a = st.sidebar.number_input("Asset A Price ($):", min_value=0.0, value=100.50, step=0.1)
input_b = st.sidebar.number_input("Asset B Price ($):", min_value=0.0, value=85.20, step=0.1)
input_vol = st.sidebar.number_input("Traded Volume:", min_value=0, value=2500, step=10)

# calculate spread automatically
calc_spread = input_a - input_b
st.sidebar.markdown(f"**Automatically calculated spread:** `{calc_spread:.2f}`")

# prediction and visualization
if st.sidebar.button("Generate Prediction", type="primary"):
    # input data into a DataFrame
    input_data = pd.DataFrame([[input_a, input_b, calc_spread, input_vol]], columns=features)

    # run prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_

    # display results
    st.subheader("Prediction Result")

    # colors for signals
    color = "green" if "BUY" in prediction else "red" if "SELL" in prediction else "gray"
    st.markdown(f"<h3 style='color: {color};'>Generated Signal: {prediction}</h3>", unsafe_allow_html=True)

    # display probabilities
    st.markdown("#### Probabilities per class:")
    prob_df = pd.DataFrame({"Class": classes, "Probability": np.round(probabilities * 100, 2)})
    prob_df["Probability"] = prob_df["Probability"].astype(str) + "%"
    st.dataframe(prob_df, hide_index=True)

# Confusion Matrix Visualization
st.divider()
st.subheader("Model Performance (Test Data)")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Confusion Matrix")
    y_predict = model.predict(X_test)
    cm = confusion_matrix(y_test, y_predict, labels=model.classes_)

    fig, ax = plt.subplots(figsize=(6, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot(cmap="Blues", values_format="d", ax=ax)
    plt.xticks(rotation=45)

    st.pyplot(fig)

with col2:
    st.markdown("#### Model Information")
    st.info(
        "This confusion matrix reflects the model's accuracy on the 10,000 entries from the test file. "
        "The main diagonal represents the correct predictions.\n\n"
        "The interface supports scaling, and the model has been cached in the application's memory to avoid "
        "downtime when pressing the prediction button."
    )