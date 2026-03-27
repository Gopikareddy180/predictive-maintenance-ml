import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = joblib.load("final_model.pkl")

# Page config
st.set_page_config(page_title="Predictive Maintenance", layout="wide")

# Title
st.title("🔧 Predictive Maintenance System")
st.markdown("### Machine Failure Prediction using Machine Learning")

# Sidebar inputs
st.sidebar.header("Enter Machine Details")

type_val = st.sidebar.selectbox("Machine Type", ["Low (L)", "Medium (M)", "High (H)"])
air_temp = st.sidebar.number_input("Air Temperature (K)", value=300.0)
process_temp = st.sidebar.number_input("Process Temperature (K)", value=310.0)
speed = st.sidebar.number_input("Rotational Speed (rpm)", value=1500)
torque = st.sidebar.number_input("Torque (Nm)", value=40.0)
tool_wear = st.sidebar.number_input("Tool Wear (min)", value=0)

# Convert type
type_map = {"Low (L)": 0, "Medium (M)": 1, "High (H)": 2}
type_encoded = type_map[type_val]

# Feature Engineering
temp_diff = process_temp - air_temp
machine_stress = torque * speed

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Summary")
    st.write(f"Type: {type_val}")
    st.write(f"Temperature Difference: {temp_diff:.2f}")
    st.write(f"Machine Stress: {machine_stress:.2f}")

# Prediction button
if st.button("🔍 Predict Machine Status"):

    input_data = np.array([[type_encoded, air_temp, process_temp,
                            speed, torque, tool_wear,
                            temp_diff, machine_stress]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    with col2:
        st.subheader("📈 Prediction Result")

        if prediction[0] == 1:
            st.error("⚠️ Machine Failure Likely")
        else:
            st.success("✅ Machine is Healthy")

        st.write(f"### Failure Probability: {probability*100:.2f}%")

        # Health score
        health_score = (1 - probability) * 100
        st.write(f"### Machine Health Score: {health_score:.2f}%")

        # Progress bar
        st.progress(int(health_score))

    # ------------------- GRAPHS SECTION -------------------
    st.markdown("---")
    st.subheader("📊 Visualization Dashboard")

    col3, col4 = st.columns(2)

    # 🔹 Bar Chart (Feature Impact)
    with col3:
        features = ["Temp Diff", "Stress", "Tool Wear"]
        values = [temp_diff, machine_stress/1000, tool_wear]

        fig1, ax1 = plt.subplots()
        ax1.bar(features, values)
        ax1.set_title("Feature Impact")
        ax1.set_ylabel("Values")
        st.pyplot(fig1)

    # 🔹 Pie Chart (Risk Contribution)
    with col4:
        labels = ["Stress", "Temperature", "Wear"]
        sizes = [machine_stress, temp_diff, tool_wear]

        fig2, ax2 = plt.subplots()
        ax2.pie(sizes, labels=labels, autopct='%1.1f%%')
        ax2.set_title("Risk Contribution")
        st.pyplot(fig2)

    # 🔹 Line Graph (Risk Trend)
    st.subheader("📈 Risk Trend")

    x = ["Temp Diff", "Stress", "Wear", "Failure Prob"]
    y = [temp_diff, machine_stress/2000, tool_wear/50, probability*100]

    fig3, ax3 = plt.subplots()
    ax3.plot(x, y, marker='o')
    ax3.set_title("Risk Pattern")
    st.pyplot(fig3)

    # ------------------- INSIGHTS -------------------
    st.markdown("---")
    st.subheader("🧠 AI Insights")

    if machine_stress > 80000:
        st.write("⚠️ High mechanical stress detected")
    if temp_diff > 20:
        st.write("⚠️ Overheating risk detected")
    if tool_wear > 150:
        st.write("⚠️ Tool wear is critical")