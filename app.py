import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Parking Prediction System", layout="centered")

st.title("Smart Parking Availability & Congestion Prediction")
st.write(
    "This app uses your **two-stage ML pipeline**: "
    "Stage 1 predicts the future congestion level, and Stage 2 uses that "
    "prediction to estimate exact future occupancy."
)

# 1. Load saved models and preprocessing objects
@st.cache_resource
def load_artifacts():
    clf = joblib.load("models/classification_model.pkl")
    reg = joblib.load("models/regression_model.pkl")
    prep = joblib.load("models/preprocessing_objects.pkl")
    return clf, reg, prep

clf_model, reg_model, prep = load_artifacts()
lot_map = prep["lot_map"]
inv_label_map = prep["inv_label_map"]
clf_cols = prep["clf_feature_cols"]
reg_cols = prep["reg_feature_cols"]

# 2. User Inputs
st.subheader("Enter Current Parking Details")

col1, col2 = st.columns(2)
with col1:
    lot_name = st.selectbox("Parking Facility", sorted(lot_map.keys()))
    capacity = st.number_input("Total Capacity (spaces)", min_value=1, value=500, step=10)
    occupancy = st.number_input("Current Occupied Cars", min_value=0, value=250, step=5)
    hour = st.slider("Hour of Day (24h)", 0, 23, 10)
    day = st.slider("Day of Month", 1, 31, 15)

with col2:
    month = st.slider("Month", 1, 12, 12)
    day_of_week = st.selectbox(
        "Day of Week",
        options=[0, 1, 2, 3, 4, 5, 6],
        format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x],
        index=1,
    )
    lag_1 = st.number_input("Previous Occupancy % (Lag 1)", 0.0, 100.0, 48.0, step=1.0)
    lag_2 = st.number_input("Occupancy % 2 Steps Ago (Lag 2)", 0.0, 100.0, 45.0, step=1.0)
    lag_3 = st.number_input("Occupancy % 3 Steps Ago (Lag 3)", 0.0, 100.0, 42.0, step=1.0)

# 3. Calculate derived features automatically
occupancy_pct = (occupancy / capacity) * 100.0
available_spaces = capacity - occupancy
is_weekend = 1 if day_of_week >= 5 else 0
rolling_mean_3 = (lag_1 + lag_2 + lag_3) / 3.0
lot_code = lot_map.get(lot_name, -1)

# 4. Predict when the button is clicked
if st.button("Predict Future Parking Availability"):
    input_data = pd.DataFrame([{
        "Capacity": capacity,
        "Occupancy": occupancy,
        "Occupancy_Pct": occupancy_pct,
        "Available_Spaces": available_spaces,
        "Hour": hour,
        "Day": day,
        "DayOfWeekNum": day_of_week,
        "Month": month,
        "IsWeekend": is_weekend,
        "Lag_1_Occ_Pct": lag_1,
        "Lag_2_Occ_Pct": lag_2,
        "Lag_3_Occ_Pct": lag_3,
        "Rolling_Mean_3_Occ_Pct": rolling_mean_3,
        "Lot_Code": lot_code,
    }])

    # Stage 1: Classification prediction
    X_clf = input_data[clf_cols]
    pred_class_num = int(clf_model.predict(X_clf)[0])
    pred_class_name = inv_label_map[pred_class_num]

    # Stage 2: Feed Stage 1 output into Regression
    input_data["Pred_Congestion"] = pred_class_num
    X_reg = input_data[reg_cols]
    pred_occ_pct = float(np.clip(reg_model.predict(X_reg)[0], 0.0, 100.0))

    # Convert % to car counts
    pred_occ_cars = int(round((pred_occ_pct / 100.0) * capacity))
    pred_avail_cars = max(0, capacity - pred_occ_cars)

    # Display results
    st.divider()
    st.subheader("Prediction Results (Next Time Interval)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Congestion Level", pred_class_name)
    m2.metric("Future Occupancy %", f"{pred_occ_pct:.1f}%")
    m3.metric("Predicted Occupied Cars", f"{pred_occ_cars}")
    m4.metric("Predicted Free Spaces", f"{pred_avail_cars}")