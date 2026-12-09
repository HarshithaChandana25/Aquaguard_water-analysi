
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Project directory
ROOT = Path(__file__).resolve().parent

# Input features
FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity"
]


def main():

    # Load dataset
    df = pd.read_csv(ROOT / "data" / "water_quality.csv")

    X = df[FEATURES]
    y = df["Potability"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Configure MLflow
    mlflow.set_experiment("AquaGuard_Water_Quality")

    # Models for comparison
    candidates = {
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        )
    }

    best_f1 = -1
    best_model = None
    best_name = None

    results = []

    # Create models directory
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    # Train and evaluate models
    for name, classifier in candidates.items():

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier)
        ])

        with mlflow.start_run(run_name=name):

            # Train
            model.fit(X_train, y_train)

            # Predict
            predictions = model.predict(X_test)

            # Calculate metrics
            metrics = {
                "accuracy": accuracy_score(
                    y_test, predictions
                ),
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, predictions, zero_division=0
                )
            }

            # Log parameters
            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model with trusted types
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
            )

            # Display results
            print(f"\n{name} Results:")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.3f}")

            results.append({
                "model": name,
                **metrics
            })

            # Select best model using F1-score
            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model = model
                best_name = name

    # Save best model
    joblib.dump(
        best_model,
        models_dir / "best_model.pkl"
    )

    # Save comparison results
    comparison_df = pd.DataFrame(results)

    comparison_df.to_csv(
        ROOT / "model_comparison.csv",
        index=False
    )

    # Final status
    print("\nTraining completed successfully!")
    print(f"Best model: {best_name}")
    print(f"Best F1-score: {best_f1:.3f}")

    print("\nGenerated files:")
    print("1. models/best_model.pkl")
    print("2. model_comparison.csv")
    print("3. MLflow experiment: AquaGuard_Water_Quality")


if __name__ == "__main__":
    main()
print("\nMLflow Tracking UI:")
print("http://127.0.0.1:5000")