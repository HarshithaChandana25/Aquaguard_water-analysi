from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

def predict_water_quality(values):
    model_path = ROOT / "models" / "best_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError("Run python train.py first.")
    model = joblib.load(model_path)
    row = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    confidence = float(max(model.predict_proba(row)[0]))
    return {
        "prediction": prediction,
        "label": "Potable (model prediction)" if prediction else "Non-potable (model prediction)",
        "confidence": confidence
    }
