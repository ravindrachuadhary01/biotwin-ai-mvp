import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="BioTwin AI - Biological Digital Twin", page_icon="🧬", layout="wide")

st.title("🧬 BioTwin AI: Personalized Biological Digital Twin (v0.1)")
st.markdown("Simulate how lifestyle changes, diet, or targeted medications impact a patient's 1-year metabolic disease progression **before** real-world intervention.")

@st.cache_resource
def load_and_train():
    diabetes = load_diabetes(as_frame=True)
    data = diabetes.frame
    data.columns = ['Age', 'Sex', 'BMI', 'Blood_Pressure', 'Total_Cholesterol', 'LDL', 'HDL', 'TCH', 'Triglycerides', 'Blood_Sugar', 'Disease_Progression']
    X = data.drop('Disease_Progression', axis=1)
    y = data['Disease_Progression']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, X

model, X = load_and_train()

st.sidebar.header("1. Select Virtual Patient")
patient_id = st.sidebar.slider("Patient ID (from Clinical Dataset)", 0, len(X)-1, 10)
patient_baseline = X.iloc[[patient_id]].copy()

st.sidebar.header("2. Simulate Intervention ('What-If')")
bmi_change = st.sidebar.slider("BMI Reduction Simulation", -0.10, 0.05, -0.04, 0.01)
bp_change = st.sidebar.slider("Blood Pressure Change", -0.10, 0.05, -0.03, 0.01)
sugar_change = st.sidebar.slider("Blood Sugar Change", -0.10, 0.05, -0.04, 0.01)
ldl_change = st.sidebar.slider("LDL Cholesterol Change", -0.10, 0.05, -0.02, 0.01)

patient_simulated = patient_baseline.copy()
patient_simulated['BMI'] += bmi_change
patient_simulated['Blood_Pressure'] += bp_change
patient_simulated['Blood_Sugar'] += sugar_change
patient_simulated['LDL'] += ldl_change

score_before = model.predict(patient_baseline)[0]
score_after = model.predict(patient_simulated)[0]
improvement = score_before - score_after

col1, col2, col3 = st.columns(3)
col1.metric("Baseline Progression Risk", f"{score_before:.1f}", "Current State", delta_color="off")
col2.metric("Simulated Progression Risk", f"{score_after:.1f}", f"{-improvement:.1f} pts", delta_color="inverse")
col3.metric("Projected Health Gain", f"{(improvement/score_before)*100:.1f}%", "Risk Reduction")

st.divider()

st.subheader("📊 Digital Twin Simulation Comparison")
chart_data = pd.DataFrame({
    "Condition": ["Baseline (No Intervention)", "Digital Twin (Post-Intervention)"],
    "1-Year Disease Progression Score": [score_before, score_after]
}).set_index("Condition")

st.bar_chart(chart_data)

with st.expander("View Underlying Biomarker Vector (Normalized Clinical Values)"):
    comparison_df = pd.concat([patient_baseline, patient_simulated])
    comparison_df.index = ["Baseline Twin", "Simulated Twin"]
    st.dataframe(comparison_df)
