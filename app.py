import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="EV Energy Consumption Prediction",
    layout="wide"
)

st.title("⚡ EV Energy Consumption Analysis & Prediction")
st.write("Mini Project | Machine Learning Deployment using Streamlit")

# =========================================================
# LOAD DATA AND MODELS
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv("data/EV_Energy_Consumption_Dataset.csv")

df = load_data()

# Load trained models, scaler, and feature columns
lr = joblib.load("models/linear_regression_model.pkl")
rf = joblib.load("models/random_forest_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")  # ⭐ Required

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
st.sidebar.header("📌 Navigation")
menu = st.sidebar.radio(
    "Go to",
    ["Dataset Overview", "EDA", "Prediction", "Model Comparison"]
)

# =========================================================
# DATASET OVERVIEW
# =========================================================
if menu == "Dataset Overview":
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    st.subheader("📐 Dataset Shape")
    st.write(df.shape)

    st.subheader("📄 Dataset Description")
    st.dataframe(df.describe())

# =========================================================
# EXPLORATORY DATA ANALYSIS
# =========================================================
elif menu == "EDA":
    st.subheader("📈 Correlation Heatmap")
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(corr, annot=True, cmap="viridis", ax=ax)
    st.pyplot(fig)

    st.subheader("📉 Energy Consumption Distribution")
    fig2, ax2 = plt.subplots()
    ax2.hist(df["Energy_Consumption_kWh"], bins=30)
    ax2.set_xlabel("Energy Consumption (kWh)")
    ax2.set_ylabel("Frequency")
    st.pyplot(fig2)

# =========================================================
# PREDICTION SECTION
# =========================================================
elif menu == "Prediction":
    st.subheader("🔮 Predict Energy Consumption")

    model_choice = st.selectbox(
        "Select Model",
        ["Linear Regression", "Random Forest"]
    )

    st.markdown("### Enter Input Values")

    # Take numeric inputs
    numeric_cols = df.drop(columns=["Energy_Consumption_kWh"]).select_dtypes(include=np.number).columns
    input_data = {}
    for col in numeric_cols:
        input_data[col] = st.number_input(
            col,
            value=float(df[col].mean())
        )

    # -----------------------------------------------------
    # Create input dataframe aligned with training features
    # -----------------------------------------------------
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0  # initialize all features to 0
    for col in input_data:
        if col in input_df.columns:
            input_df[col] = input_data[col]

    # -----------------------------------------------------
    # Make prediction
    # -----------------------------------------------------
    if st.button("Predict Energy Consumption"):
        if model_choice == "Linear Regression":
            scaled_input = scaler.transform(input_df)
            prediction = lr.predict(scaled_input)[0]
        else:
            prediction = rf.predict(input_df)[0]

        st.success(f"🔋 Predicted Energy Consumption: **{prediction:.2f} kWh**")

# =========================================================
# MODEL COMPARISON
# =========================================================
elif menu == "Model Comparison":
    st.subheader("📊 Model Comparison (Actual vs Predicted)")

    df_copy = df.copy()

    # ----------------------------
    # Preprocess dataset same as training
    # ----------------------------
    if 'Vehicle_ID' in df_copy.columns:
        df_copy.drop(columns=['Vehicle_ID'], inplace=True)

    if 'Timestamp' in df_copy.columns:
        df_copy['Timestamp'] = pd.to_datetime(df_copy['Timestamp'], errors='coerce')
        df_copy['Hour'] = df_copy['Timestamp'].dt.hour
        df_copy.drop(columns=['Timestamp'], inplace=True)

    # Handle missing values
    num_cols = df_copy.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df_copy.select_dtypes(include=['object', 'category']).columns.tolist()

    for col in num_cols:
        df_copy[col].fillna(df_copy[col].median(), inplace=True)
    for col in cat_cols:
        df_copy[col].fillna(df_copy[col].mode()[0], inplace=True)

    # One-hot encoding
    df_copy = pd.get_dummies(df_copy, columns=cat_cols, drop_first=True)

    # Align columns with training data
    for col in feature_columns:
        if col not in df_copy.columns:
            df_copy[col] = 0  # add missing columns

    df_copy = df_copy[feature_columns]  # reorder

    # Features and target
    X = df_copy
    y = df["Energy_Consumption_kWh"]

    # Scale for Linear Regression
    X_scaled = scaler.transform(X)

    # Predictions
    lr_pred = lr.predict(X_scaled)
    rf_pred = rf.predict(X)

    # Plot comparison (first 50 samples)
    fig3, ax3 = plt.subplots(figsize=(12, 5))
    ax3.plot(y.values[:50], label="Actual", marker='o')
    ax3.plot(lr_pred[:50], label="Linear Regression", marker='x')
    ax3.plot(rf_pred[:50], label="Random Forest", marker='s')
    ax3.set_xlabel("Sample Index")
    ax3.set_ylabel("Energy Consumption (kWh)")
    ax3.legend()
    st.pyplot(fig3)
