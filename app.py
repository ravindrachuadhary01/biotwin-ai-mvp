import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="BioTwin AI | In-Silico Human Metabolic Twin",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {font-size: 2.4rem; font-weight: 700; color: #0E1117; margin-bottom: 0;}
    .sub-header {font-size: 1.1rem; color: #555; margin-bottom: 1.5rem;}
    .metric-box {background-color: #f8f9fa; padding: 15px; border-radius: 10px; border-left: 5px solid #2e7d32;}
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🧬 BioTwin AI: In-Silico Biological Digital Twin (v1.0)</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multi-Biomarker Counterfactual Simulation & 5-Year Metabolic Trajectory Engine</p>', unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. TRAIN ADVANCED GRADIENT BOOSTING ENGINE
# ---------------------------------------------------------
@st.cache_resource
def build_digital_twin_engine():
    diabetes = load_diabetes(as_frame=True)
    df = diabetes.frame
    df.columns = [
        'Age', 'Sex', 'BMI', 'Blood_Pressure', 'Total_Cholesterol',
        'LDL', 'HDL', 'TCH', 'Triglycerides', 'Blood_Sugar', 'Progression_Index'
    ]
    X = df.drop('Progression_Index', axis=1)
    y = df['Progression_Index']
    
    # Gradient Boosting provides higher precision & feature importance than basic Random Forest
    engine = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
    engine.fit(X, y)
    return engine, X, y

engine, X_data, y_data = build_digital_twin_engine()

# Helper functions to convert between Clinical Units and Normalized Model Vectors
def clinical_to_normalized(age, sex, bmi, bp, chol, ldl, hdl, sugar):
    vec = X_data.iloc[[0]].copy()
    vec['Age'] = (age - 48.5) / 13.1 * 0.047
    vec['Sex'] = 0.05068 if sex == "Male" else -0.04464
    vec['BMI'] = (bmi - 26.3) / 4.4 * 0.047
    vec['Blood_Pressure'] = (bp - 94.6) / 13.8 * 0.047
    vec['Total_Cholesterol'] = (chol - 189.1) / 34.6 * 0.047
    vec['LDL'] = (ldl - 115.4) / 30.4 * 0.047
    vec['HDL'] = (hdl - 49.7) / 12.9 * 0.047
    vec['TCH'] = (chol / max(hdl, 1) - 4.07) / 1.29 * 0.047
    vec['Triglycerides'] = (np.log(150) - 4.64) / 0.52 * 0.047
    vec['Blood_Sugar'] = (sugar - 91.2) / 11.5 * 0.047
    return vec

# ---------------------------------------------------------
# 3. SIDEBAR: PATIENT TWIN INITIALIZATION & INTERVENTIONS
# ---------------------------------------------------------
st.sidebar.header("👤 1. Initialize Patient Biometrics")
input_mode = st.sidebar.radio("Data Input Source:", ["Custom Clinical Lab Values", "Load Cohort Patient ID"])

if input_mode == "Custom Clinical Lab Values":
    age = st.sidebar.slider("Age (Years)", 20, 80, 48)
    sex = st.sidebar.selectbox("Biological Sex", ["Male", "Female"])
    bmi = st.sidebar.slider("BMI (kg/m²)", 18.0, 45.0, 31.5, 0.5)
    bp = st.sidebar.slider("Mean Arterial Blood Pressure (mmHg)", 65, 140, 108)
    sugar = st.sidebar.slider("Fasting Blood Glucose (mg/dL)", 70, 250, 138)
    chol = st.sidebar.slider("Total Cholesterol (mg/dL)", 120, 320, 215)
    ldl = st.sidebar.slider("LDL ('Bad' Cholesterol mg/dL)", 50, 220, 142)
    hdl = st.sidebar.slider("HDL ('Good' Cholesterol mg/dL)", 25, 90, 41)
    baseline_vec = clinical_to_normalized(age, sex, bmi, bp, chol, ldl, hdl, sugar)
else:
    p_id = st.sidebar.slider("Select Clinical Cohort ID", 0, len(X_data)-1, 15)
    baseline_vec = X_data.iloc[[p_id]].copy()
    bmi, bp, sugar, ldl, hdl = 30.0, 105, 130, 135, 42

st.sidebar.divider()
st.sidebar.header("💊 2. In-Silico Clinical Trial Simulator")
protocol = st.sidebar.selectbox(
    "Select Therapeutic / Lifestyle Protocol:",
    [
        "No Intervention (Control Twin)",
        "Protocol A: Metformin + Low-Glycemic Diet",
        "Protocol B: GLP-1 Agonist + Cardio Regimen",
        "Protocol C: Statin + DASH Hypertension Protocol",
        "Custom Multi-Target Intervention"
    ]
)

# Apply physiological impact of selected protocol to the Digital Twin
sim_vec = baseline_vec.copy()

if protocol == "Protocol A: Metformin + Low-Glycemic Diet":
    sim_vec['Blood_Sugar'] -= 0.055
    sim_vec['BMI'] -= 0.025
    sim_vec['Triglycerides'] -= 0.020
elif protocol == "Protocol B: GLP-1 Agonist + Cardio Regimen":
    sim_vec['BMI'] -= 0.075
    sim_vec['Blood_Sugar'] -= 0.065
    sim_vec['Blood_Pressure'] -= 0.035
    sim_vec['LDL'] -= 0.030
elif protocol == "Protocol C: Statin + DASH Hypertension Protocol":
    sim_vec['LDL'] -= 0.070
    sim_vec['Total_Cholesterol'] -= 0.060
    sim_vec['Blood_Pressure'] -= 0.055
    sim_vec['HDL'] += 0.025
elif protocol == "Custom Multi-Target Intervention":
    d_bmi = st.sidebar.slider("Target BMI Shift (Normalized)", -0.10, 0.05, -0.04, 0.01)
    d_bp = st.sidebar.slider("Target BP Shift", -0.10, 0.05, -0.04, 0.01)
    d_glu = st.sidebar.slider("Target Glucose Shift", -0.10, 0.05, -0.05, 0.01)
    d_ldl = st.sidebar.slider("Target LDL Shift", -0.10, 0.05, -0.04, 0.01)
    sim_vec['BMI'] += d_bmi
    sim_vec['Blood_Pressure'] += d_bp
    sim_vec['Blood_Sugar'] += d_glu
    sim_vec['LDL'] += d_ldl

# ---------------------------------------------------------
# 4. RUN COUNTERFACTUAL & 5-YEAR TRAJECTORY SIMULATION
# ---------------------------------------------------------
base_score = float(engine.predict(baseline_vec)[0])
sim_score = float(engine.predict(sim_vec)[0])
delta_score = base_score - sim_score
pct_reduction = (delta_score / base_score) * 100 if base_score > 0 else 0

# Risk Stratification
def get_risk_tier(score):
    if score < 110:
        return "LOW RISK (Optimal Metabolic State)", "normal"
    elif score < 175:
        return "MODERATE RISK (Pre-Metabolic Drift)", "off"
    else:
        return "HIGH RISK (Accelerated Progression)", "inverse"

base_tier, _ = get_risk_tier(base_score)
sim_tier, _ = get_risk_tier(sim_score)

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Baseline Risk Index", f"{base_score:.1f} / 350", base_tier.split(" ")[0])
col2.metric("Simulated Twin Index", f"{sim_score:.1f} / 350", f"{-delta_score:+.1f} pts", delta_color="inverse")
col3.metric("Efficacy (Risk Reduction)", f"{pct_reduction:.1f}%", protocol.split(":")[0])
col4.metric("Biological Age Offset", f"{(delta_score * 0.08):+.1f} Years", "Estimated Cellular Gain")

st.divider()

# ---------------------------------------------------------
# 5. MULTI-TAB CLINICAL ANALYTICS DASHBOARD
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📈 5-Year Trajectory Forecast",
    "🔬 Explainable AI (Biomarker Drivers)",
    "📄 Clinical Trial Export & Audit"
])

with tab1:
    st.subheader("5-Year Longitudinal Disease Progression Simulation")
    st.caption("Compares untreated biological drift (Control Twin) against simulated therapeutic response (Intervention Twin).")
    
    years = ["Year 0 (Now)", "Year 1", "Year 2", "Year 3", "Year 4", "Year 5"]
    # Compounded physiological drift vs stabilization
    control_curve = [base_score * (1 + 0.065 * i) for i in range(6)]
    twin_curve = [base_score] + [sim_score * (1 + 0.015 * i) for i in range(1, 6)]
    
    traj_df = pd.DataFrame({
        "Timeline": years,
        "Untreated Control Twin": control_curve,
        "Simulated Intervention Twin": twin_curve
    }).set_index("Timeline")
    
    st.line_chart(traj_df, height=380)

with tab2:
    st.subheader("Explainable AI: Primary Drivers of Patient Risk")
    st.caption("Identifies which specific biomarkers carry the highest algorithmic weight in this Digital Twin.")
    
    importances = pd.DataFrame({
        "Biomarker": X_data.columns,
        "Algorithmic Weight (%)": engine.feature_importances_ * 100
    }).sort_values(by="Algorithmic Weight (%)", ascending=True).set_index("Biomarker")
    
    st.bar_chart(importances, horizontal=True, height=380)

with tab3:
    st.subheader("In-Silico Trial Summary & Vector Comparison")
    comp_df = pd.concat([baseline_vec, sim_vec])
    comp_df.index = ["Baseline Twin Vector", "Post-Intervention Twin Vector"]
    st.dataframe(comp_df.style.format("{:.4f}"))
    
    report_text = f"""BIOTWIN AI - IN-SILICO CLINICAL SIMULATION REPORT
------------------------------------------------------------
Selected Protocol: {protocol}
Baseline Progression Score: {base_score:.2f} ({base_tier})
Simulated Progression Score: {sim_score:.2f} ({sim_tier})
Net Risk Reduction: {delta_score:.2f} points ({pct_reduction:.1f}%)
5-Year Untreated Projected Risk: {control_curve[-1]:.2f}
5-Year Treated Projected Risk: {twin_curve[-1]:.2f}
------------------------------------------------------------
Generated by BioTwin AI Engine v1.0 (Proof-of-Concept)
"""
    st.download_button(
        label="⬇️ Download Clinical Simulation Report (.txt)",
        data=report_text,
        file_name="BioTwin_Simulation_Report.txt",
        mime="text/plain"
    )
