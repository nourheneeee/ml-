"""
CardioRisk - heart-disease screening demo (G5, Ensemble Learning project)

Run:   streamlit run app.py
Needs: models/heart_d1_final.joblib (created by the notebook, section 7.5)
Educational prototype only - NOT a medical device.
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

HERE = Path(__file__).resolve().parent          # folder of this file (works on Streamlit Cloud)
sys.path.insert(0, str(HERE))
import heart_ensembles  # noqa: E402,F401  (needed to load the custom model classes)

MODEL_PATH = HERE / "models" / "heart_d1_final.joblib"

NAMES = {"age": "Age (years)", "sex": "Sex", "chest_pain_type": "Chest pain type",
         "resting_bp": "Resting blood pressure (mmHg)", "cholesterol": "Cholesterol (mg/dl)",
         "fasting_blood_sugar": "Fasting blood sugar", "resting_ecg": "Resting ECG",
         "max_heart_rate": "Max heart rate (bpm)", "exercise_angina": "Exercise-induced angina",
         "oldpeak": "ST depression - oldpeak (mm)", "st_slope": "ST slope"}

st.set_page_config(page_title="CardioRisk", page_icon="❤️", layout="wide")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


saved = load_model(str(MODEL_PATH))
model, threshold, features = saved["model"], saved["threshold"], saved["features"]

st.title("❤️ CardioRisk – heart-disease screening (demo)")
st.caption(f"Model: {saved['name']}, trained on 734 patients from 5 hospitals (D1 training set). "
           "Educational prototype, not a medical device.")

# ---- 1. patient form ----
patient = {}
with st.sidebar:
    st.header("Patient data")
    for f in features:
        if f in saved["labels"]:                                   # categorical feature
            options = saved["labels"][f]
            patient[f] = st.selectbox(NAMES[f], list(options), format_func=options.get)
        elif f == "cholesterol" and st.checkbox("Cholesterol not measured"):
            patient[f] = float("nan")                              # the pipeline imputes it
        else:                                                      # numeric feature
            low, high, median = saved["numeric_ranges"][f]
            patient[f] = st.number_input(NAMES[f], low, high, median, step=0.1 if f == "oldpeak" else 1.0)

# ---- 2. prediction ----
X = pd.DataFrame([patient])[features]
risk = model.predict_proba(X)[0, 1]

c1, c2, c3 = st.columns(3)
c1.metric("Risk of heart disease", f"{risk:.0%}")
c2.metric("Screening threshold", f"{threshold:.0%}")
c3.metric("Result", "Refer to cardiologist" if risk >= threshold else "Low risk")
m = saved["test_metrics"]
st.caption(f"On the test set at this threshold: sensitivity {m['sensitivity (recall)']:.0%}, "
           f"specificity {m['specificity']:.0%}.")

# ---- 3. explanation ----
st.subheader("Why this prediction? (SHAP)")
predict = lambda A: model.predict_proba(pd.DataFrame(A, columns=features))[:, 1]
explainer = shap.PermutationExplainer(predict, shap.maskers.Independent(saved["background"]), seed=0)
values = explainer(X).values[0]                                    # one SHAP value per feature

contrib = pd.DataFrame({"feature": [NAMES[f] for f in features],
                        "value": [str(patient[f]) for f in features],
                        "shap": values})
contrib = contrib.reindex(contrib["shap"].abs().sort_values().index)  # biggest effect at the top

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#c0392b" if v > 0 else "#2471a3" for v in contrib["shap"]]
ax.barh(contrib["feature"] + " = " + contrib["value"], contrib["shap"] * 100, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Effect on the risk (percentage points)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
st.pyplot(fig)
st.caption("Red bars push the risk up, blue bars push it down.")
