import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

st.set_page_config(page_title="Rain Prediction App", layout="wide")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Rainfall.csv")     # <-- Replace with your CSV name
    return df

df = load_data()

st.title("🌧️ Rain Prediction System")
st.write("Enter atmospheric values to predict **rain probability**.")

# -----------------------------
# PREPROCESSING & MODEL TRAINING
# -----------------------------
# Assume dataset must contain "rain" or "Rain" column as target
# 1 = rain, 0 = no rain

# Find the rain column automatically
target_col = None
for col in df.columns:
    if col.lower() in ["rain", "raintoday", "willrain"]:
        target_col = col
        break

if target_col is None:
    st.error("❌ No target column found. Please add a 'rain' column (0/1).")
    st.stop()

X = df.drop(columns=[target_col])
y = df[target_col]

# Handle missing values
X = X.fillna(X.mean())

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Best ML Model → RandomForest (ideal for weather classification)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)
model.fit(X_train, y_train)

# Accuracy
acc = accuracy_score(y_test, model.predict(X_test))
st.success(f"Model Trained Successfully! 🎉 | Accuracy: **{acc*100:.2f}%**")

# -----------------------------
# USER INPUT UI
# -----------------------------
st.header("📥 Enter Weather Parameters")

user_input = []

for col in X.columns:
    min_val = float(df[col].min())
    max_val = float(df[col].max())
    mean_val = float(df[col].mean())

    # Use slider for numeric ranges
    val = st.slider(
        f"{col}",
        min_value=min_val,
        max_value=max_val,
        value=mean_val
    )
    user_input.append(val)

# Convert to numpy
user_array = np.array(user_input).reshape(1, -1)

# Scale using the same scaler
user_scaled = scaler.transform(user_array)

# -----------------------------
# PREDICT BUTTON
# -----------------------------
if st.button("🔮 Predict Rain Possibility"):
    prediction = model.predict(user_scaled)[0]
    probability = model.predict_proba(user_scaled)[0][1] * 100

    if prediction == 1:
        st.subheader("🌧️ Prediction: **Rain Expected**")
        st.write(f"💧 Rain Probability: **{probability:.2f}%**")
    else:
        st.subheader("☀️ Prediction: **No Rain**")
        st.write(f"💧 Rain Probability: **{probability:.2f}%**")

