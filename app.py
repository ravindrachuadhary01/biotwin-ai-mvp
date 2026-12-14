import streamlit as st
import pandas as pd
import numpy as np
import re
import json
import hashlib
from datetime import datetime
from pypdf import PdfReader
from scipy.integrate import odeint
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import BayesianRidge

# =========================================================
# 1. INSTITUTIONAL CLINICAL UI & STYLING
# =========================================================
st.set_page_config(
    page_title="BioTwin AI v3.0 | Quantitative Systems Pharmacology & Digital Twin",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .hero-box {
        background: linear-gradient(135deg, #091e2c 0%, #16384c 55%, #1f5673 100%);
        padding: 22px 28px;
        border-radius: 12px;
        color: white;
        margin-bottom: 18px;
        border-left: 6px solid #00e676;
    }
    .hero-box h1 {margin: 0; font-size: 1.95rem; color: #ffffff; letter-spacing: -0.5px;}
    .hero-box p {margin: 6px 0 0 0; font-size: 0.98rem; color: #b0bec5;}
    .badge {
        display: inline-block;
        background-color: #e8f5e9;
        color: #1b5e20;
        padding: 4px 10px;
        border-radius: 5px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid #81c784;
        margin-right: 8px;
    }
    </style>
    <div class="hero-box">
        <h1>🧬 BioTwin AI v3.0 — Hybrid Mechanistic & ML Human Digital Twin</h1>
        <p>Bergman ODE Glucose-Insulin Dynamics • PK/PD Dose-Response Titration • In-Silico Randomized Clinical Trials (RCT) • HL7 FHIR Export</p>
    </div>
""", unsafe_allow_html=True)

st.markdown(
    '<span class="badge">⚙️ Hybrid Core: Mechanistic ODE + Bayesian Ensemble</span>'
    '<span class="badge">🧪 PK/PD Dose-Toxicity Engine</span>'
    '<span class="badge">🔒 DPDP / HIPAA SHA-256 Zero-PHI</span>'
    '<span class="badge">🏥 HL7 FHIR R4 Ready</span>',
    unsafe_allow_html=True
)
st.write("")

# =========================================================
# 2. HYBRID ENGINE: BAYESIAN ML + MECHANISTIC ODE PHYSIOLOGY
# =========================================================
@st.cache_resource
def load_hybrid_engine():
    diabetes = load_diabetes(as_frame=True)
    df = diabetes.frame
    df.columns = [
        'Age', 'Sex', 'BMI', 'Blood_Pressure', 'Total_Cholesterol',
        'LDL', 'HDL', 'TCH', 'Triglycerides', 'Blood_Sugar', 'Progression_Index'
    ]
    X = df.drop('Progression_Index', axis=1)
    y = df['Progression_Index']

    m_gbr = GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=3, random_state=42).fit(X, y)
    m_rf = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42).fit(X, y)
    m_bayes = BayesianRidge().fit(X, y)
    return (m_gbr, m_rf, m_bayes), X

models, X_ref = load_hybrid_engine()

def predict_ensemble(vec):
    preds = np.array([m.predict(vec)[0] for m in models])
    mean_val = float(np.mean(preds))
    std_val = float(np.std(preds))
    return mean_val, max(25.0, mean_val - 1.96 * std_val), min(350.0, mean_val + 1.96 * std_val)

def clinical_to_vector(age, sex, bmi, bp, chol, ldl, hdl, trig, sugar):
    vec = X_ref.iloc[[0]].copy()
    vec['Age'] = (age - 48.5) / 13.1 * 0.047
    vec['Sex'] = 0.05068 if sex == "Male" else -0.04464
    vec['BMI'] = (bmi - 26.3) / 4.4 * 0.047
    vec['Blood_Pressure'] = (bp - 94.6) / 13.8 * 0.047
    vec['Total_Cholesterol'] = (chol - 189.1) / 34.6 * 0.047
    vec['LDL'] = (ldl - 115.4) / 30.4 * 0.047
    vec['HDL'] = (hdl - 49.7) / 12.9 * 0.047
    vec['TCH'] = (chol / max(hdl, 1) - 4.07) / 1.29 * 0.047
    vec['Triglycerides'] = (np.log(max(trig, 40)) - 4.64) / 0.52 * 0.047
    vec['Blood_Sugar'] = (sugar - 91.2) / 11.5 * 0.047
    return vec

# Mechanistic Bergman Minimal Model (ODEs for 24-Hour Glucose-Insulin Dynamics)
def simulate_24h_glucose_ode(fasting_glucose, bmi, drug_name, dose_mg):
    t = np.linspace(0, 24, 288)  # 5-minute resolution over 24 hours
    # Insulin sensitivity inversely scales with BMI and fasting glucose
    Si = max(0.15, 1.2 - (bmi - 22.0) * 0.035 - (fasting_glucose - 90.0) * 0.004)
    
    # Pharmacodynamic (PD) Hill Equation Emax drug effect
    drug_params = {
        "None (Untreated Baseline)": {"emax": 0.0, "ec50": 1.0, "sens_boost": 0.0},
        "Metformin (Oral Biguanide)": {"emax": 0.32, "ec50": 750.0, "sens_boost": 0.35},
        "Semaglutide (GLP-1 Agonist)": {"emax": 0.45, "ec50": 0.5, "sens_boost": 0.55},
        "Empagliflozin (SGLT2 Inhibitor)": {"emax": 0.36, "ec50": 10.0, "sens_boost": 0.25},
    }
    p = drug_params[drug_name]
    drug_effect = (p["emax"] * dose_mg) / (p["ec50"] + dose_mg) if dose_mg > 0 else 0.0
    effective_Si = Si * (1.0 + p["sens_boost"] * (drug_effect / max(p["emax"], 1e-5)))

    def bergman_odes(y, time):
        G, X_ins, I = y
        # Meal glucose spikes at Breakfast (8h), Lunch (13h), Dinner (20h)
        meal_flux = (
            45.0 * np.exp(-((time - 8.0) ** 2) / 0.4) +
            60.0 * np.exp(-((time - 13.0) ** 2) / 0.5) +
            55.0 * np.exp(-((time - 20.0) ** 2) / 0.5)
        )
        Gb = fasting_glucose * (1.0 - 0.55 * drug_effect)
        Ib = 12.0
        p1 = 0.028  # Glucose effectiveness
        p2 = 0.025  # Insulin action decay
        p3 = effective_Si * 0.000015
        n_clear = 0.18  # Insulin clearance rate

        dGdt = -p1 * (G - Gb) - X_ins * G + meal_flux
        dXdt = -p2 * X_ins + p3 * (I - Ib)
        dIdt = max(0.0, 0.08 * (G - Gb)) - n_clear * (I - Ib)
        return [dGdt, dXdt, dIdt]

    y0 = [fasting_glucose * (1.0 - 0.55 * drug_effect), 0.0, 12.0]
    sol = odeint(bergman_odes, y0, t)
    glucose_curve = np.clip(sol[:, 0], 52.0, 380.0)
    return t, glucose_curve, drug_effect

# =========================================================
# 3. PDF LAB REPORT PARSER
# =========================================================
def parse_lab_pdf(raw_text):
    extracted = {}
    patterns = {
        "sugar": r"(?:glucose|fbs|fasting blood sugar|blood sugar)[^\d]{0,15}(\d{2,3}(?:\.\d+)?)",
        "chol": r"(?:total cholesterol|cholesterol)[^\d]{0,15}(\d{2,3}(?:\.\d+)?)",
        "ldl": r"(?:ldl)[^\d]{0,15}(\d{2,3}(?:\.\d+)?)",
        "hdl": r"(?:hdl)[^\d]{0,15}(\d{2,3}(?:\.\d+)?)",
        "trig": r"(?:triglycerides|tg)[^\d]{0,15}(\d{2,3}(?:\.\d+)?)",
        "bp": r"(?:blood pressure|bp|map)[^\d]{0,15}(\d{2,3})",
        "bmi": r"(?:bmi)[^\d]{0,15}(\d{2}(?:\.\d+)?)",
        "age": r"(?:age)[^\d]{0,10}(\d{2})"
    }
    txt = raw_text.lower()
    for k, pat in patterns.items():
        m = re.search(pat, txt)
        if m:
            extracted[k] = float(m.group(1))
    return extracted

# =========================================================
# 4. SIDEBAR: BIOMETRIC INGESTION & PK/PD DOSING
# =========================================================
st.sidebar.header("🏥 1. Patient Biometric Ingestion")
raw_id = st.sidebar.text_input("Patient ID / MRN (Auto-Hashed)", "JPR-SMS-2026-089")
anon_hash = hashlib.sha256(raw_id.encode()).hexdigest()[:12].upper()
st.sidebar.caption(f"Zero-PHI Twin Token: `BT-{anon_hash}`")

mode = st.sidebar.radio("Input Source:", ["Clinical Biomarker Sliders", "Upload Diagnostic PDF"])
defaults = {"age": 52, "bmi": 31.5, "bp": 108, "sugar": 148, "chol": 222, "ldl": 148, "hdl": 39, "trig": 185}

if mode == "Upload Diagnostic PDF":
    pdf_file = st.sidebar.file_uploader("Upload Blood Report PDF", type=["pdf"])
    if pdf_file:
        reader = PdfReader(pdf_file)
        text_dump = "\n".join([p.extract_text() or "" for p in reader.pages])
        parsed = parse_lab_pdf(text_dump)
        defaults.update({k: int(v) if k in ["age", "bp", "sugar", "chol", "ldl", "hdl", "trig"] else v for k, v in parsed.items()})
        st.sidebar.success(f"Parsed {len(parsed)} biomarkers automatically.")

age = st.sidebar.slider("Age (Years)", 20, 85, int(defaults["age"]))
sex = st.sidebar.selectbox("Biological Sex", ["Male", "Female"])
bmi = st.sidebar.slider("BMI (kg/m²)", 17.0, 45.0, float(defaults["bmi"]), 0.5)
bp = st.sidebar.slider("Mean Arterial BP (mmHg)", 65, 145, int(defaults["bp"]))
sugar = st.sidebar.slider("Fasting Plasma Glucose (mg/dL)", 65, 280, int(defaults["sugar"]))
chol = st.sidebar.slider("Total Cholesterol (mg/dL)", 110, 340, int(defaults["chol"]))
ldl = st.sidebar.slider("LDL Cholesterol (mg/dL)", 40, 230, int(defaults["ldl"]))
hdl = st.sidebar.slider("HDL Cholesterol (mg/dL)", 20, 95, int(defaults["hdl"]))
trig = st.sidebar.slider("Triglycerides (mg/dL)", 50, 450, int(defaults["trig"]))

st.sidebar.divider()
st.sidebar.header("💊 2. PK/PD Drug & Dose Titration")
drug_choice = st.sidebar.selectbox(
    "Select Pharmacological Agent:",
    [
        "None (Untreated Baseline)",
        "Metformin (Oral Biguanide)",
        "Semaglutide (GLP-1 Agonist)",
        "Empagliflozin (SGLT2 Inhibitor)"
    ],
    index=2
)

dose_ranges = {
    "None (Untreated Baseline)": (0.0, 0.0, 0.0, 0.0, "mg"),
    "Metformin (Oral Biguanide)": (250.0, 2500.0, 1000.0, 250.0, "mg/day"),
    "Semaglutide (GLP-1 Agonist)": (0.25, 2.0, 1.0, 0.25, "mg/week"),
    "Empagliflozin (SGLT2 Inhibitor)": (5.0, 25.0, 10.0, 5.0, "mg/day")
}
d_min, d_max, d_def, d_step, d_unit = dose_ranges[drug_choice]
dose_val = st.sidebar.slider(f"Administered Dose ({d_unit})", d_min, d_max, d_def, d_step) if d_max > 0 else 0.0

# =========================================================
# 5. EXECUTE HYBRID SIMULATIONS
# =========================================================
# 1. ODE 24-Hour Continuous Glucose Dynamics
t_hrs, g_base_curve, _ = simulate_24h_glucose_ode(sugar, bmi, "None (Untreated Baseline)", 0.0)
_, g_sim_curve, pd_efficacy = simulate_24h_glucose_ode(sugar, bmi, drug_choice, dose_val)

# Compute Time-in-Range (TIR: 70-140 mg/dL) & Hypoglycemia Safety Risk (<70 mg/dL)
