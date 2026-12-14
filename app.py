
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ==========================================================
# BIOTWIN AI - EDUCATIONAL DIGITAL TWIN DASHBOARD
# Synthetic data only. Not a medical or diagnostic tool.
# ==========================================================

st.set_page_config(
    page_title="BioTwin AI | Digital Twin",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------- CUSTOM CSS -------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 0%, rgba(0,245,212,.10), transparent 27%),
        radial-gradient(circle at 95% 8%, rgba(123,97,255,.13), transparent 25%),
        linear-gradient(135deg, #050914 0%, #091323 55%, #07101d 100%);
    color: #e8f0fb;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081321, #0b1727);
    border-right: 1px solid rgba(0,245,212,.16);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    padding: 28px 30px;
    border-radius: 22px;
    margin-bottom: 20px;
    background: linear-gradient(120deg, rgba(12,35,57,.96), rgba(22,20,54,.88));
    border: 1px solid rgba(0,245,212,.28);
    box-shadow: 0 15px 50px rgba(0,0,0,.25);
}

.hero h1 {
    margin: 0;
    font-size: clamp(2rem, 4vw, 3.1rem);
    font-weight: 800;
    letter-spacing: -1.5px;
    background: linear-gradient(90deg,#00f5d4,#00bbf9,#a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #a8b8cc;
    margin-top: 8px;
}

.eyebrow {
    color: #00f5d4;
    font-family: 'DM Mono', monospace;
    font-size: .72rem;
    letter-spacing: 2px;
}

.pill {
    display: inline-block;
    margin: 14px 7px 0 0;
    padding: 6px 11px;
    border-radius: 30px;
    color: #8fffee;
    background: rgba(0,245,212,.08);
    border: 1px solid rgba(0,245,212,.23);
    font-size: .72rem;
}

.metric {
    background: linear-gradient(145deg, rgba(17,35,56,.94), rgba(10,23,39,.94));
    border: 1px solid rgba(151,181,214,.14);
    border-top: 2px solid #00d8c0;
    border-radius: 16px;
    padding: 17px 18px;
    min-height: 118px;
}

.metric-label {
    color: #93a8bf;
    font-size: .72rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}

.metric-value {
    color: #f4f8ff;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 5px;
}

.metric-note {
    color: #7ee9dc;
    font-size: .76rem;
    margin-top: 3px;
}

.panel {
    background: rgba(12,27,45,.72);
    border: 1px solid rgba(151,181,214,.13);
    border-radius: 18px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

.small-muted {
    color: #91a4ba;
    font-size: .82rem;
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(0,245,212,.45);
    background: linear-gradient(90deg,#087f82,#1766a5);
    color: white;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #00f5d4 !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ------------------------- HELPER FUNCTIONS -------------------------

def stable_demo_id(label):
    """Create a display token, not a security mechanism."""
    return hashlib.sha256(
        label.encode("utf-8")
    ).hexdigest()[:10].upper()


def make_chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,28,46,.62)",
        font=dict(color="#dce8f5", family="Manrope"),
        margin=dict(l=18, r=18, t=45, b=18),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.12
        ),
        xaxis=dict(
            gridcolor="rgba(180,205,230,.10)"
        ),
        yaxis=dict(
            gridcolor="rgba(180,205,230,.10)"
        )
    )
    return fig


def simulate_glucose(
    baseline_glucose,
    meal_load,
    activity,
    sleep_hours,
    stress
):
    """
    Educational toy simulation only.
    This is not a physiological or medical model.
    """

    hours = np.linspace(0, 24, 289)
    dt = hours[1] - hours[0]

    glucose = np.zeros_like(hours)
    glucose[0] = baseline_glucose

    recovery = (
        0.075
        + 0.004 * activity
        + 0.0015 * max(0, sleep_hours - 6)
    )

    stress_offset = max(0, stress - 3) * 0.55

    meal_times = np.array([8.0, 13.0, 19.5])
    meal_weights = np.array([0.85, 1.0, 0.9])
    meal_amplitudes = meal_load * meal_weights

    for i in range(1, len(hours)):
        h = hours[i]
        meal_input = 0.0

        for mt, amp in zip(meal_times, meal_amplitudes):
            meal_input += amp * np.exp(
                -0.5 * ((h - mt) / 0.48) ** 2
            )

        target = baseline_glucose + stress_offset

        derivative = (
            -recovery * (glucose[i - 1] - target)
            + meal_input
        )

        glucose[i] = glucose[i - 1] + derivative * dt

    return hours, np.clip(glucose, 55, 300)


def synthetic_cohort(n=240, seed=21):
    """Generate fictional sample records."""

    rng = np.random.default_rng(seed)

    age = rng.integers(18, 81, n)

    bmi = np.clip(
        rng.normal(26.5, 4.8, n),
        16,
        48
    )

    activity = np.clip(
        rng.normal(4.5, 2.0, n),
        0,
        10
    )

    sleep = np.clip(
        rng.normal(7.0, 1.1, n),
        3.5,
        10
    )

    glucose = np.clip(
        88
        + 1.05 * (bmi - 23)
        + 0.22 * (age - 40)
        - 1.2 * activity
        + rng.normal(0, 12, n),
        60,
        220
    )

    return pd.DataFrame({
        "Participant": [
            f"SYN-{i:03d}" for i in range(1, n + 1)
        ],
        "Age": age,
        "BMI": bmi.round(1),
        "Activity (hrs/week)": activity.round(1),
        "Sleep (hrs)": sleep.round(1),
        "Illustrative glucose": glucose.round(1),
    })


# ------------------------- SIDEBAR -------------------------

st.sidebar.markdown("## 🧬 BIOTWIN CONTROL")
st.sidebar.caption("EDUCATIONAL DIGITAL TWIN • DEMO MODE")
st.sidebar.markdown("---")

profile_name = st.sidebar.text_input(
    "Demo profile label",
    "MY-DEMO-TWIN"
)

demo_token = stable_demo_id(
    profile_name.strip() or "MY-DEMO-TWIN"
)

st.sidebar.markdown(
    f"""
    <div class="small-muted">Local display token</div>
    <div style="font-family:DM Mono;color:#00f5d4">
        BT-{demo_token}
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.caption("Display token only. Not encryption.")

st.sidebar.markdown("### Scenario inputs")

age = st.sidebar.slider(
    "Age (years)", 18, 85, 35
)

bmi = st.sidebar.slider(
    "BMI (kg/m²)", 16.0, 45.0, 25.0, 0.5
)

baseline_glucose = st.sidebar.slider(
    "Starting glucose value (mg/dL)",
    65, 180, 95
)

meal_load = st.sidebar.slider(
    "Illustrative meal input",
    0.0, 12.0, 5.0, 0.5
)

activity = st.sidebar.slider(
    "Activity level (hours/week)",
    0.0, 14.0, 4.0, 0.5
)

sleep_hours = st.sidebar.slider(
    "Sleep duration (hours)",
    3.0, 10.0, 7.0, 0.5
)

stress = st.sidebar.slider(
    "Stress scenario (1 = low, 10 = high)",
    1, 10, 4
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Use fictional/demo values only. This application does not "
    "diagnose conditions, estimate personal disease risk, "
    "or recommend medication."
)


# ------------------------- HEADER -------------------------

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            BIOINTELLIGENCE / DIGITAL HEALTH LAB
        </div>

        <h1>
            🧬 BioTwin AI
            <span style="font-size:.48em;color:#b8c9dc">
                OS 4.0
            </span>
        </h1>

        <p>
            Interactive human-systems sandbox |
            Scenario simulation |
            Synthetic cohort analytics
        </p>

        <span class="pill">◈ SCENARIO ENGINE</span>
        <span class="pill">◈ INTERACTIVE TELEMETRY</span>
        <span class="pill">◈ SYNTHETIC COHORT LAB</span>
        <span class="pill">◈ DEMO MODE</span>
    </div>
    """,
    unsafe_allow_html=True
)

st.warning(
    "Research and learning demo only. Charts use simplified "
    "equations and fictional data. They are not validated "
    "physiology, medical predictions, glucose monitoring, "
    "or treatment guidance. Do not enter identifiable "
    "or real patient information."
)


# ------------------------- SIMULATION -------------------------

hours, glucose_curve = simulate_glucose(
    baseline_glucose,
    meal_load,
    activity,
    sleep_hours,
    stress
)

time_in_demo_band = float(
    np.mean(
        (glucose_curve >= 70) &
        (glucose_curve <= 140)
    ) * 100
)

peak_value = float(np.max(glucose_curve))
mean_value = float(np.mean(glucose_curve))

bmi_category = (
    "Below 18.5" if bmi < 18.5 else
    "18.5–24.9" if bmi < 25 else
    "25.0–29.9" if bmi < 30 else
    "30 or above"
)


# ------------------------- KPI CARDS -------------------------

k1, k2, k3, k4 = st.columns(4)

kpi_data = [
    (k1, "SIMULATION WINDOW", "24 HOURS", "289 time points"),
    (k2, "SIMULATED PEAK", f"{peak_value:.1f}", "Illustrative output"),
    (k3, "SIMULATED MEAN", f"{mean_value:.1f}", "Illustrative output"),
    (k4, "TIME IN DISPLAY BAND", f"{time_in_demo_band:.1f}%", "Illustrative only"),
]

for col, label, value, note in kpi_data:
    with col:
        st.markdown(
            f"""
            <div class="metric">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ------------------------- TABS -------------------------

overview_tab, simulation_tab, biomarker_tab, cohort_tab, about_tab = st.tabs(
    [
        "◈ Command Center",
        "◉ Scenario Simulator",
        "◎ Biomarker Explorer",
        "▦ Synthetic Cohort",
        "ⓘ Model Notes"
    ]
)


# ==========================================================
# TAB 1: COMMAND CENTER
# ==========================================================

with overview_tab:

    left, right = st.columns([1.65, 1])

    with left:

        st.markdown("### 24-hour scenario signal")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=hours,
                y=glucose_curve,
                mode="lines",
                name="Simulated signal",
                line=dict(color="#00e5c3", width=3),
                fill="tozeroy",
                fillcolor="rgba(0,229,195,.08)"
            )
        )

        fig.add_hrect(
            y0=70,
            y1=140,
            fillcolor="rgba(0,187,249,.08)",
            line_width=0,
            annotation_text="Illustrative display band"
        )

        for meal_hour, meal_name in [
            (8, "Meal 1"),
            (13, "Meal 2"),
            (19.5, "Meal 3")
        ]:

            fig.add_vline(
                x=meal_hour,
                line_dash="dot",
                line_color="rgba(167,139,250,.55)"
            )

            fig.add_annotation(
                x=meal_hour,
                y=1.02,
                yref="paper",
                text=meal_name,
                showarrow=False
            )

        fig.update_layout(
            title="Synthetic glucose-like curve",
            xaxis_title="Hour of day",
            yaxis_title="Illustrative value (mg/dL)",
            yaxis_range=[
                50,
                max(160, peak_value + 15)
            ]
        )

        st.plotly_chart(
            make_chart_layout(fig, 390),
            use_container_width=True
        )

    with right:

        st.markdown("### Twin snapshot")

        st.markdown(
            f"""
            <div class="panel">
                <div class="small-muted">PROFILE TOKEN</div>

                <div style="font:500 1.1rem 'DM Mono';color:#00f5d4">
                    BT-{demo_token}
                </div>

                <hr style="border-color:rgba(180,205,230,.12)">

                <div class="small-muted">SCENARIO PARAMETERS</div>

                <p><b>Age:</b> {age} years</p>
                <p><b>BMI input:</b> {bmi:.1f} ({bmi_category})</p>
                <p><b>Activity:</b> {activity:.1f} hours/week</p>
                <p><b>Sleep:</b> {sleep_hours:.1f} hours</p>
                <p><b>Stress setting:</b> {stress}/10</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Signal summary")

        st.metric(
            "Peak-to-start change",
            f"{peak_value - baseline_glucose:+.1f}"
        )

        st.metric(
            "Display-band time",
            f"{time_in_demo_band:.1f}%"
        )

        st.caption(
            "These values describe this toy simulation only."
        )

    st.markdown("### System architecture")

    a, b, c, d = st.columns(4)

    architecture = [
        (a, "01", "INPUT LAYER", "Fictional scenario controls"),
        (b, "02", "SIMULATION", "Simple time-step equation"),
        (c, "03", "ANALYTICS", "Statistics and charts"),
        (d, "04", "VISUALIZATION", "Interactive dashboard"),
    ]

    for col, number, title, description in architecture:

        with col:

            st.markdown(
                f"""
                <div class="panel">
                    <div class="eyebrow">{number}</div>
                    <b>{title}</b>
                    <p class="small-muted">{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================================
# TAB 2: SCENARIO SIMULATOR
# ==========================================================

with simulation_tab:

    st.markdown("### Scenario comparison lab")

    st.caption(
        "Compare two sets of illustrative assumptions."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        alt_activity = st.slider(
            "Alternative activity (hours/week)",
            0.0,
            14.0,
            min(10.0, activity + 2),
            0.5
        )

    with c2:
        alt_sleep = st.slider(
            "Alternative sleep (hours)",
            3.0,
            10.0,
            min(9.0, sleep_hours + 1),
            0.5
        )

    with c3:
        alt_stress = st.slider(
            "Alternative stress (1–10)",
            1,
            10,
            max(1, stress - 1)
        )

    alt_hours, alt_curve = simulate_glucose(
        baseline_glucose,
        meal_load,
        alt_activity,
        alt_sleep,
        alt_stress
    )

    # FIXED INDENTATION: This entire block is inside
    # with simulation_tab.

    fig_compare = go.Figure()

    fig_compare.add_trace(
        go.Scatter(
            x=hours,
            y=glucose_curve,
            name="Current scenario",
            line=dict(color="#00e5c3", width=3)
        )
    )

    fig_compare.add_trace(
        go.Scatter(
            x=alt_hours,
            y=alt_curve,
            name="Alternative scenario",
            line=dict(color="#a78bfa", width=3, dash="dash")
        )
    )

    fig_compare.add_hrect(
        y0=70,
        y1=140,
        fillcolor="rgba(0,187,249,.07)",
        line_width=0
    )

    fig_compare.update_layout(
        title="Scenario A vs Scenario B",
        xaxis_title="Hour of day",
        yaxis_title="Illustrative value (mg/dL)"
    )

    st.plotly_chart(
        make_chart_layout(fig_compare, 420),
        use_container_width=True
    )

    alt_band = float(
        np.mean(
            (alt_curve >= 70) &
            (alt_curve <= 140)
        ) * 100
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Current display-band time",
        f"{time_in_demo_band:.1f}%"
    )

    m2.metric(
        "Alternative display-band time",
        f"{alt_band:.1f}%",
        f"{alt_band - time_in_demo_band:+.1f} pp"
    )

    m3.metric(
        "Alternative peak",
        f"{np.max(alt_curve):.1f}"
    )

    st.info(
        "A change in this toy model is not evidence that "
        "a real-world intervention will have the same effect."
    )


# ==========================================================
# TAB 3: BIOMARKER EXPLORER
# ==========================================================

with biomarker_tab:

    st.markdown("### Input profile explorer")

    st.caption(
        "Visualizes scenario inputs. It does not classify "
        "health or diagnose disease."
    )

    profile = pd.DataFrame({
        "Input": [
            "Age",
            "BMI",
            "Starting glucose",
            "Activity",
            "Sleep",
            "Stress"
        ],
        "Value": [
            age,
            bmi,
            baseline_glucose,
            activity,
            sleep_hours,
            stress
        ],
        "Unit": [
            "years",
            "kg/m²",
            "mg/dL",
            "hours/week",
            "hours",
            "1–10 scale"
        ]
    })

    display_profile = profile.copy()

    max_value = display_profile["Value"].abs().max()

    if max_value > 0:
        display_profile["Normalized display"] = (
            display_profile["Value"] / max_value * 100
        ).round(1)
    else:
        display_profile["Normalized display"] = 0

    fig_bar = px.bar(
        display_profile,
        x="Input",
        y="Normalized display",
        color="Input",
        hover_data=["Value", "Unit"],
        title="Relative input scale"
    )

    fig_bar.update_layout(
        showlegend=False,
        yaxis_title="Relative display (0–100)"
    )

    st.plotly_chart(
        make_chart_layout(fig_bar, 360),
        use_container_width=True
    )

    categories = [
        "Starting glucose",
        "BMI",
        "Age",
        "Activity",
        "Sleep",
        "Stress"
    ]

    values = [
        baseline_glucose / 180,
        bmi / 45,
        age / 85,
        activity / 14,
        sleep_hours / 10,
        stress / 10
    ]

    fig_radar = go.Figure()

    fig_radar.add_trace(
        go.Scatterpolar(
            r=values + values[:1],
            theta=categories + categories[:1],
            fill="toself",
            name="Current inputs",
            line=dict(color="#00e5c3", width=2)
        )
    )

    fig_radar.update_layout(
        title="Scenario radar",
        polar=dict(
            bgcolor="rgba(13,28,46,.55)",
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        )
    )

    st.plotly_chart(
        make_chart_layout(fig_radar, 390),
        use_container_width=True
    )

    st.dataframe(
        profile,
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# TAB 4: SYNTHETIC COHORT
# ==========================================================

with cohort_tab:

    st.markdown("### Synthetic population analytics")

    st.caption(
        "All records are randomly generated fictional samples."
    )

    cohort_size = st.select_slider(
        "Synthetic cohort size",
        options=[100, 150, 200, 240, 300, 500],
        value=240
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=99999,
        value=21,
        step=1
    )

    cohort = synthetic_cohort(
        int(cohort_size),
        int(seed)
    )

    ca, cb, cc = st.columns(3)

    ca.metric(
        "Synthetic records",
        f"{len(cohort):,}"
    )

    cb.metric(
        "Mean illustrative glucose",
        f"{cohort['Illustrative glucose'].mean():.1f}"
    )

    cc.metric(
        "Mean BMI input",
        f"{cohort['BMI'].mean():.1f}"
    )

    hist = px.histogram(
        cohort,
        x="Illustrative glucose",
        nbins=24,
        marginal="box",
        title="Synthetic value distribution",
        color_discrete_sequence=["#00cdb5"]
    )

    st.plotly_chart(
        make_chart_layout(hist, 370),
        use_container_width=True
    )

    scatter = px.scatter(
        cohort,
        x="BMI",
        y="Illustrative glucose",
        color="Activity (hrs/week)",
        size="Sleep (hrs)",
        hover_data=["Participant", "Age"],
        title="Synthetic BMI vs illustrative value",
        color_continuous_scale="Teal"
    )

    st.plotly_chart(
        make_chart_layout(scatter, 410),
        use_container_width=True
    )

    st.dataframe(
        cohort.head(30),
        use_container_width=True,
        hide_index=True
    )

    csv = cohort.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download synthetic cohort CSV",
        data=csv,
        file_name="biotwin_synthetic_cohort.csv",
        mime="text/csv"
    )


# ==========================================================
# TAB 5: MODEL NOTES
# ==========================================================

with about_tab:

    st.markdown("### What this application actually does")

    st.markdown("""
    - Accepts fictional scenario inputs.
    - Runs a simple numerical time-step simulation.
    - Compares two illustrative scenarios.
    - Visualizes scenario inputs.
    - Generates fictional synthetic cohort records.
    - Exports synthetic cohort data as CSV.
    """)

    st.markdown("### What it does not do")

    st.error(
        "It does not calculate a validated diabetes score, "
        "predict personal disease risk, model real insulin "
        "pharmacology, simulate medication effects, recommend "
        "drugs or doses, or replace a clinician or laboratory test."
    )

    st.markdown("### Model limitations")

    st.write(
        "The simulation uses simplified mathematical equations. "
        "Its outputs are illustrative and should not be interpreted "
        "as real physiological measurements or medical predictions."
    )

    st.markdown("### Engineering roadmap")

    st.markdown("""
    1. Add automated tests for simulation functions.
    2. Add secure authentication if required.
    3. Add a properly documented data layer.
    4. Keep personal health information out of this demo.
    5. Any clinical research use would require qualified experts,
       validated datasets, ethics review and formal validation.
    """)


# ------------------------- FOOTER -------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#71869d;font-size:.75rem">
        BIOTWIN AI • EDUCATIONAL DIGITAL TWIN SANDBOX • SYNTHETIC DATA ONLY
    </div>
    """,
    unsafe_allow_html=True
)
