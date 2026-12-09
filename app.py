from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
LABELS = {
    "ph": "pH", "Hardness": "Hardness", "Solids": "Total dissolved solids",
    "Chloramines": "Chloramines", "Sulfate": "Sulfate",
    "Conductivity": "Conductivity", "Organic_carbon": "Organic carbon",
    "Trihalomethanes": "Trihalomethanes", "Turbidity": "Turbidity"
}
DEFAULTS = {
    "ph": 7.1, "Hardness": 190., "Solids": 14000., "Chloramines": 7.,
    "Sulfate": 320., "Conductivity": 410., "Organic_carbon": 13.5,
    "Trihalomethanes": 60., "Turbidity": 3.2
}
LIMITS = {
    "ph": (0., 14.), "Hardness": (0., 500.), "Solids": (0., 60000.),
    "Chloramines": (0., 15.), "Sulfate": (0., 700.),
    "Conductivity": (0., 1200.), "Organic_carbon": (0., 40.),
    "Trihalomethanes": (0., 150.), "Turbidity": (0., 15.)
}

st.set_page_config(page_title="AquaGuard", page_icon="💧", layout="wide")
st.title("💧 AquaGuard")
st.caption("Water Quality Prediction and MLOps Demonstration")
st.warning(
    "Educational demonstration only. The included dataset is synthetic. "
    "This model output is not a laboratory result or proof that water is safe to drink."
)

model_path = ROOT / "models" / "best_model.pkl"
data_path = ROOT / "data" / "water_quality.csv"
comparison_path = ROOT / "model_comparison.csv"
if not model_path.exists():
    st.error("Model not found. Run `python train.py` in the project folder first.")
    st.stop()

model = joblib.load(model_path)
training_data = pd.read_csv(data_path)
st.subheader("1. Enter water parameters")
left, right = st.columns(2)
values = {}
for i, feature in enumerate(FEATURES):
    with (left if i % 2 == 0 else right):
        low, high = LIMITS[feature]
        values[feature] = st.number_input(
            LABELS[feature], min_value=low, max_value=high,
            value=DEFAULTS[feature], step=0.1
        )

if st.button("Predict water quality", type="primary", use_container_width=True):
    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    confidence = float(max(model.predict_proba(row)[0]))
    st.subheader("2. Prediction result")
    if prediction:
        st.success(f"Model prediction: Potable · estimated model confidence {confidence:.1%}")
    else:
        st.error(f"Model prediction: Non-potable · estimated model confidence {confidence:.1%}")
    st.caption("Model confidence is not a safety guarantee.")

    st.subheader("3. Parameter analysis")
    rows = []
    for feature in FEATURES:
        low = training_data[feature].quantile(.05)
        high = training_data[feature].quantile(.95)
        rows.append({
            "Parameter": LABELS[feature],
            "Entered value": round(values[feature], 2),
            "Compared with demo data (5th–95th percentile)":
                "Within range" if low <= values[feature] <= high else "Outside range"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("These are dataset-relative ranges, not official drinking-water standards.")

st.divider()
st.subheader("4. Model comparison")
if comparison_path.exists():
    comparison = pd.read_csv(comparison_path)
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.bar_chart(comparison.set_index("model")[["accuracy", "precision", "recall", "f1_score"]])
else:
    st.info("Run `python train.py` to generate model comparison results.")
