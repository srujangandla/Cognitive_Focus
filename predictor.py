import joblib
import numpy as np
import pandas as pd
import shap

# ==========================================================
# LOAD MODEL
# ==========================================================

stacked = joblib.load("models/stacked_model.pkl")
scaler = joblib.load("models/scaler.pkl")
xgb_model = joblib.load("models/xgb_model.pkl")

shap_explainer = shap.TreeExplainer(xgb_model)

# ==========================================================
# FEATURE LIST
# ==========================================================

RAW_FEATS = [
    "sleep_enc",
    "mental_energy",
    "decision_enc",
    "distract_enc",
    "screen_enc",
    "mental_fatigue",
    "mental_clarity",
    "recall_enc",
    "tasks_enc",
    "effort_enc",
    "satisfaction",
    "time_enc",
    "hour"
]

ENG_FEATS = [
    "cognitive_overload",
    "distraction_vuln",
    "restoration_potential",
    "productive_efficiency",
    "memory_focus_align",
    "net_cog_balance"
]

ALL_FEATS = RAW_FEATS + ENG_FEATS

# ==========================================================
# LABELS
# ==========================================================

FOCUS_LABELS = {
    0: "Very Low Focus",
    1: "Low Focus",
    2: "Moderate Focus",
    3: "High Focus",
    4: "Flow State"
}

RECOMMENDATIONS = {
    0: "Take a break and reduce cognitive load.",
    1: "Minimize distractions before deep work.",
    2: "Use short focused work sessions.",
    3: "Good state for productive work.",
    4: "Ideal state for complex and creative tasks."
}

# ==========================================================
# INPUT MAPS
# ==========================================================

SLEEP_MAP_W = {
    "< 4 hours": 1,
    "4-6 hours": 2,
    "6-8 hours": 3,
    "8+ hours": 4
}

DECISION_MAP_W = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

DISTRACT_MAP_W = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

SCREEN_MAP_W = {
    "<30 min": 1,
    "30-60 min": 2,
    "1-2 hrs": 3,
    "2-4 hrs": 4,
    "4-6 hrs": 5,
    "6+ hrs": 6
}

EFFORT_MAP_W = {
    "Easy": 1,
    "Moderate": 2,
    "High": 3
}

TOD_MAP_W = {
    "Morning": 0,
    "Afternoon": 1,
    "Evening": 2,
    "Night": 3
}

TOD_HOUR = {
    "Morning": 8,
    "Afternoon": 13,
    "Evening": 18,
    "Night": 22
}

BURNOUT_MSG = {
    (5, 1): "HIGH BURNOUT RISK",
    (4, 1): "BURNOUT RISK",
    (5, 2): "MODERATE BURNOUT RISK"
}

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

def engineer_features(d):

    d = d.copy()

    d["cognitive_overload"] = (
        d["decision_enc"] + d["mental_fatigue"]
    ) / np.maximum(
        d["mental_energy"] + d["mental_clarity"],
        0.1
    )

    d["distraction_vuln"] = (
        d["distract_enc"] * d["screen_enc"]
    ) / np.maximum(
        d["mental_clarity"],
        1
    )

    d["restoration_potential"] = (
        d["sleep_enc"] *
        (5 - d["mental_fatigue"])
    ) / 4

    d["productive_efficiency"] = (
        d["tasks_enc"] *
        d["satisfaction"]
    ) / np.maximum(
        d["effort_enc"],
        1
    )

    d["memory_focus_align"] = (
        (d["recall_enc"] - 739) / 30
    ) * d["mental_clarity"]

    d["net_cog_balance"] = (
        d["mental_energy"]
        + d["mental_clarity"]
        - d["mental_fatigue"]
        - d["decision_enc"]
    )

    return d

# ==========================================================
# PREDICTION
# ==========================================================

def run_prediction(
    sl,
    en,
    fa,
    cl,
    de,
    di,
    sc,
    re,
    ta,
    ef,
    sa,
    tod
):

    row = {
        "sleep_enc": SLEEP_MAP_W[sl],
        "mental_energy": en,
        "decision_enc": DECISION_MAP_W[de],
        "distract_enc": DISTRACT_MAP_W[di],
        "screen_enc": SCREEN_MAP_W[sc],
        "mental_fatigue": fa,
        "mental_clarity": cl,
        "recall_enc": float(re),
        "tasks_enc": float(ta),
        "effort_enc": EFFORT_MAP_W[ef],
        "satisfaction": sa,
        "time_enc": TOD_MAP_W[tod],
        "hour": TOD_HOUR[tod]
    }

    inp = pd.DataFrame([row])

    inp = engineer_features(inp)

    inp_s = scaler.transform(
        inp[ALL_FEATS]
    )
    
    shap_values = shap_explainer.shap_values(inp_s)

    if isinstance(shap_values, list):
        shap_scores = np.mean(
            [np.abs(v[0]) for v in shap_values],
            axis=0
        )

    else: 
        shap_scores = np.abs(shap_values)

    if shap_scores.ndim == 3:
        shap_scores = shap_scores.mean(axis=2)[0]

    elif shap_scores.ndim == 2:
        shap_scores = shap_scores[0]

    else:
        shap_scores = shap_scores

    shap_df = pd.DataFrame({
    "Feature": ALL_FEATS,
    "Importance": shap_scores
    })
    shap_df = shap_df.sort_values(
        "Importance",
        ascending=False
        ).head(10)
    pred = int(
        stacked.predict(inp_s)[0]
    )

    proba = stacked.predict_proba(inp_s)[0]

    eng = {
        "Cognitive Overload":
            round(float(inp["cognitive_overload"].iloc[0]), 3),

        "Distraction Vulnerability":
            round(float(inp["distraction_vuln"].iloc[0]), 3),

        "Restoration Potential":
            round(float(inp["restoration_potential"].iloc[0]), 3),

        "Net Cognitive Balance":
            round(float(inp["net_cog_balance"].iloc[0]), 3)
    }

    burnout = BURNOUT_MSG.get(
        (fa, en),
        "No burnout risk detected"
    )

    label = FOCUS_LABELS.get(pred, f"Level {pred}")

    return {
        "prediction": pred,
        "label": label,
        "probabilities": proba,
        "engineered_features": eng,
        "burnout": burnout,
        "recommendation": RECOMMENDATIONS.get(pred),
        "shap": shap_df
    }

