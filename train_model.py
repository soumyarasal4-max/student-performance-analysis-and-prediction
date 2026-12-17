"""
Train and evaluate student performance prediction models.
Run: python train_model.py
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance_demo.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "study_hours", "attendance_percentage", "previous_score",
    "assignment_score", "sleep_hours"
]
TARGET = "final_score"

def main():
    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocess = ColumnTransformer(
        transformers=[("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), FEATURES)]
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, random_state=42, max_depth=8
        )
    }

    results = []
    best_name, best_pipeline, best_r2 = None, None, float("-inf")

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessing", preprocess),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        predictions = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        results.append({
            "model": name, "MAE": round(mae, 3),
            "RMSE": round(rmse, 3), "R2": round(r2, 3)
        })
        if r2 > best_r2:
            best_name, best_pipeline, best_r2 = name, pipe, r2

    joblib.dump(best_pipeline, MODEL_DIR / "student_performance_model.joblib")
    metrics = {
        "best_model": best_name,
        "feature_columns": FEATURES,
        "target_column": TARGET,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "results": results,
        "dataset_note": "The included dataset is synthetic demonstration data."
    }
    with open(OUTPUT_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    comparison = pd.DataFrame(results)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'student_performance_model.joblib'}")

if __name__ == "__main__":
    main()
