import streamlit as st
import pandas as pd
import plotly.express as px
from predictor import run_prediction

st.set_page_config(
    page_title="CognitiveFlow AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>

.block-container{
    padding-top:1rem;
    max-width:1400px;
}

[data-testid="stMetric"]{
    background:#f8fafc;
    border:1px solid #e5e7eb;
    padding:15px;
    border-radius:14px;
}

.main-title{
    text-align:center;
    font-size:3rem;
    font-weight:700;
}

.sub-title{
    text-align:center;
    color:#64748b;
    margin-bottom:25px;
}

.project-card{
    background:#f8fafc;
    padding:20px;
    border-radius:15px;
    border:1px solid #e5e7eb;
}

</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>🧠 CognitiveFlow AI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Cognitive Focus Classification Using Stacked Ensemble Learning</div>", unsafe_allow_html=True)

# =========================
# SIDEBAR NAVIGATION
# =========================
with st.sidebar:

    st.title("🧠 CognitiveFlow AI")

    page = st.radio(
        "Navigation",
        ["🏠 Project Details", "🚀 Live Prediction"]
    )

# =========================
# PROJECT PAGE
# =========================
if page == "🏠 Project Details":

    st.title("📌 Project Overview")

    st.markdown("""
    CognitiveFlow AI is an explainable machine learning system that predicts cognitive focus states.

    ### Key Features
    - Sleep & recovery analysis
    - Mental energy tracking
    - Cognitive fatigue modeling
    - Environmental impact detection
    - Productivity signals

    ### Models Used
    - Random Forest
    - Gradient Boosting
    - XGBoost
    - Logistic Regression
    - KNN

    ### Output Classes
    1. Very Low Focus  
    2. Low Focus  
    3. Moderate Focus  
    4. High Focus  
    5. Flow State  

    ### Explainability
    SHAP is used to explain predictions.
    """)

    st.stop()

# =========================
# LIVE PREDICTION PAGE
# =========================
st.markdown("---")
st.header("🎯 Prediction Inputs")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("😴 Recovery")

    sleep = st.selectbox(
        "Sleep Duration",
        ["< 4 hours", "4-6 hours", "6-8 hours", "8+ hours"]
    )

    energy = st.slider("Mental Energy", 1, 5, 3)
    fatigue = st.slider("Mental Fatigue", 1, 5, 3)
    clarity = st.slider("Mental Clarity", 1, 5, 3)

with col2:

    st.subheader("🌐 Environment")

    decision = st.selectbox("Decision Load", ["Low", "Medium", "High"])
    distraction = st.selectbox("Distractions", ["Low", "Medium", "High"])
    screen = st.selectbox(
        "Screen Time",
        ["<30 min", "30-60 min", "1-2 hrs", "2-4 hrs", "4-6 hrs", "6+ hrs"]
    )
    tod = st.selectbox("Time Of Day", ["Morning", "Afternoon", "Evening", "Night"])

with col3:

    st.subheader("📈 Performance")

    recall = 739

    tasks = st.slider("Tasks Completed", 0, 10, 3)
    effort = st.selectbox("Effort Level", ["Easy", "Moderate", "High"])
    satisfaction = st.slider("Satisfaction", 1, 5, 3)

predict_btn = st.button("🚀 Analyze Focus State", use_container_width=True)

if predict_btn:

    result = run_prediction(
        sleep,
        energy,
        fatigue,
        clarity,
        decision,
        distraction,
        screen,
        recall,
        tasks,
        effort,
        satisfaction,
        tod
    )

    pred = result["prediction"]
    label = result["label"]
    probs = result["probabilities"]
    eng = result["engineered_features"]
    burnout = result["burnout"]
    recommendation = result["recommendation"]
    shap_df = result["shap"]

    confidence = max(probs) * 100

    st.markdown("---")
    st.header("🎯 Focus Assessment")

    if pred == 4:
        st.success(f"🌟 {label}")
    elif pred == 3:
        st.info(f"🔥 {label}")
    elif pred == 2:
        st.warning(f"⚡ {label}")
    else:
        st.error(f"⚠️ {label}")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Focus State", label)

    with c2:
        st.metric("Model Confidence", f"{confidence:.1f}%")

    with c3:
        st.metric("Focus Level", f"{pred+1}/5")

    st.header("💡 Recommendation")
    st.info(recommendation)

    st.header("📊 Focus Probability Distribution")

    labels = [
        "Very Low Focus",
        "Low Focus",
        "Moderate Focus",
        "High Focus",
        "Flow State"
    ]

    prob_df = pd.DataFrame({
        "Focus State": labels,
        "Probability": probs
    })

    fig = px.bar(
        prob_df,
        x="Focus State",
        y="Probability",
        text="Probability"
    )

    fig.update_traces(texttemplate="%{y:.1%}", textposition="outside")
    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)

    st.header("🧠 Cognitive Indicators")

    a, b = st.columns(2)

    with a:
        st.metric("Cognitive Overload", eng["Cognitive Overload"])
        st.metric("Distraction Vulnerability", eng["Distraction Vulnerability"])

    with b:
        st.metric("Restoration Potential", eng["Restoration Potential"])
        st.metric("Net Cognitive Balance", eng["Net Cognitive Balance"])

    st.header("🔍 SHAP Explainability")

    shap_fig = px.bar(
        shap_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h"
    )

    st.plotly_chart(shap_fig, use_container_width=True)

    st.header("⚠ Wellness Signal")

    if "RISK" in burnout:
        st.error(burnout)
    else:
        st.success(burnout)

    with st.expander("📄 Detailed Prediction Data"):

        st.subheader("Probability Table")
        st.dataframe(prob_df, use_container_width=True)

        st.subheader("Engineered Features")
        st.json(eng)

        st.subheader("SHAP Importance")
        st.dataframe(shap_df, use_container_width=True)

st.markdown("---")

st.caption("CognitiveFlow AI • Explainable Stacked Ensemble Cognitive State Prediction")