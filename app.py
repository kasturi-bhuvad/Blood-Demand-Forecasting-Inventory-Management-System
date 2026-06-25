import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ----------------------------
# LOAD MODEL & FEATURES
# ----------------------------

model = pickle.load(open("blood_demand_model.pkl", "rb"))
feature_columns = pickle.load(open("feature_columns.pkl", "rb"))

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="Blood Demand Forecasting Dashboard",
    layout="wide"
)

st.title("🩸 Blood Demand Forecasting & Inventory Management System")

st.markdown(
    "Predict blood demand, monitor inventory levels, and generate shortage alerts."
)

# ----------------------------
# INPUTS
# ----------------------------

st.sidebar.header("Forecast Inputs")

forecast_date = st.sidebar.date_input("Forecast Date")

hospital_type = st.sidebar.selectbox(
    "Hospital Type",
    ["Children", "General", "Trauma"]
)

season = st.sidebar.selectbox(
    "Season",
    ["Spring", "Summer", "Autumn", "Winter"]
)

trauma_cases = st.sidebar.number_input(
    "Trauma Cases",
    min_value=0,
    value=10
)

surgeries_scheduled = st.sidebar.number_input(
    "Surgeries Scheduled",
    min_value=0,
    value=15
)

icu_occupancy = st.sidebar.slider(
    "ICU Occupancy (%)",
    0,
    100,
    70
)

is_holiday = st.sidebar.selectbox(
    "Holiday?",
    ["No", "Yes"]
)

month = forecast_date.month
day = forecast_date.day
weekday = forecast_date.weekday()

holiday_value = 1 if is_holiday == "Yes" else 0

# ----------------------------
# INVENTORY
# ----------------------------

st.sidebar.subheader("🩸 Current Inventory")

inventory = {
    "O+": st.sidebar.number_input("O+ Inventory", min_value=0, value=120),
    "O-": st.sidebar.number_input("O- Inventory", min_value=0, value=40),
    "A+": st.sidebar.number_input("A+ Inventory", min_value=0, value=100),
    "A-": st.sidebar.number_input("A- Inventory", min_value=0, value=35),
    "B+": st.sidebar.number_input("B+ Inventory", min_value=0, value=80),
    "B-": st.sidebar.number_input("B- Inventory", min_value=0, value=25),
    "AB+": st.sidebar.number_input("AB+ Inventory", min_value=0, value=50),
    "AB-": st.sidebar.number_input("AB- Inventory", min_value=0, value=15)
}

blood_groups = ["O+","O-","A+","A-","B+","B-","AB+","AB-"]

if st.button("Predict Demand"):

    results = []

    for blood in blood_groups:

        row = pd.DataFrame(0, index=[0], columns=feature_columns)

        row["is_holiday"] = holiday_value
        row["trauma_cases"] = trauma_cases
        row["surgeries_scheduled"] = surgeries_scheduled
        row["icu_occupancy"] = icu_occupancy
        row["month"] = month
        row["day"] = day
        row["weekday"] = weekday

        blood_col = f"blood_type_{blood}"
        if blood_col in row.columns:
            row[blood_col] = 1

        hospital_col = f"hospital_type_{hospital_type}"
        if hospital_col in row.columns:
            row[hospital_col] = 1

        season_col = f"season_{season}"
        if season_col in row.columns:
            row[season_col] = 1

        prediction = model.predict(row)[0]
        prediction = max(0, round(prediction))

        current_inventory = inventory[blood]
        gap = current_inventory - prediction

        if gap < 0:
            status = "Critical Shortage"
        elif gap < prediction * 0.2:
            status = "Low Stock"
        else:
            status = "Healthy"

        results.append({
            "Blood Type": blood,
            "Predicted Demand": prediction,
            "Inventory": current_inventory,
            "Gap": gap,
            "Status": status
        })

    results_df = pd.DataFrame(results)

    st.info(
        f"""
📅 Forecast Date: {forecast_date}

🏥 Hospital Type: {hospital_type}

🍂 Season: {season}

🚑 Trauma Cases: {trauma_cases}

🩺 Surgeries Scheduled: {surgeries_scheduled}

🏨 ICU Occupancy: {icu_occupancy}%

🎉 Holiday: {is_holiday}
"""
    )

    total_demand = results_df["Predicted Demand"].sum()
    total_inventory = results_df["Inventory"].sum()

    critical_count = (
        results_df["Status"] == "Critical Shortage"
    ).sum()

    shortage_units = abs(
        results_df[results_df["Gap"] < 0]["Gap"]
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Predicted Demand", total_demand)
    col2.metric("Current Inventory", total_inventory)
    col3.metric("Critical Shortages", critical_count)
    col4.metric("Units Short", shortage_units)

    st.divider()

    st.subheader("📊 Blood Group Forecast")

    st.dataframe(results_df, use_container_width=True)

    csv = results_df.to_csv(index=False)

    st.download_button(
        "📥 Download Forecast Report",
        csv,
        file_name="blood_demand_forecast.csv",
        mime="text/csv"
    )

    st.subheader("📈 Inventory vs Predicted Demand")

    fig, ax = plt.subplots(figsize=(8, 4))

    x = np.arange(len(results_df))
    width = 0.4

    ax.bar(
        x - width/2,
        results_df["Inventory"],
        width,
        label="Inventory"
    )

    ax.bar(
        x + width/2,
        results_df["Predicted Demand"],
        width,
        label="Demand"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Blood Type"])
    ax.legend()

    st.pyplot(fig)

    st.subheader("🚨 Active Alerts")

    critical = results_df[results_df["Status"] == "Critical Shortage"]
    low_stock = results_df[results_df["Status"] == "Low Stock"]

    for _, alert in critical.iterrows():
        st.error(
            f"🚨 CRITICAL SHORTAGE - {alert['Blood Type']} | "
            f"Demand: {alert['Predicted Demand']} | "
            f"Inventory: {alert['Inventory']} | "
            f"Deficit: {abs(alert['Gap'])} units"
        )

    for _, alert in low_stock.iterrows():
        st.warning(
            f"⚠️ LOW STOCK - {alert['Blood Type']} | "
            f"Demand: {alert['Predicted Demand']} | "
            f"Inventory: {alert['Inventory']}"
        )

    if len(critical) == 0 and len(low_stock) == 0:
        st.success("✅ All blood groups have sufficient inventory.")

    st.subheader("💡 Recommendations")

    if len(critical) > 0:
        st.error(
            "Emergency donor drive required for: "
            + ", ".join(critical["Blood Type"])
        )

    if len(low_stock) > 0:
        st.warning(
            "Increase collection efforts for: "
            + ", ".join(low_stock["Blood Type"])
        )

    if len(critical) == 0 and len(low_stock) == 0:
        st.success("Maintain current inventory strategy.")
