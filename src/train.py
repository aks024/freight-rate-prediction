from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
VALIDATION_START = pd.Timestamp("2025-01-22")

TARGET = "posted_rate"

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
]

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "month",
    "day",
    "dayofweek",
    "log_distance",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def prepare_features(df):
    """Create features shared by training and prediction datasets."""
    result = df.copy()

    required = [
        "pickup", "delivery", "equipment",
        "distance", "weight", "date",
    ]

    missing = [col for col in required if col not in result.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result["date"] = pd.to_datetime(result["date"], errors="coerce")

    if result["date"].isna().any():
        raise ValueError("Invalid or missing dates found.")

    for col in ["distance", "weight"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    # Negative freight weights are physically invalid.
    result.loc[result["weight"] < 0, "weight"] = np.nan

    result["month"] = result["date"].dt.month
    result["day"] = result["date"].dt.day
    result["dayofweek"] = result["date"].dt.dayofweek

    result["log_distance"] = np.log1p(
        result["distance"].clip(lower=0)
    )

    return result[FEATURES]


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def build_models():
    return {
        "Median Baseline": DummyRegressor(strategy="median"),

        "Ridge Regression": Ridge(alpha=10.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def main():
    print("=" * 65)
    print("FREIGHT RATE PREDICTION — MODEL TRAINING")
    print("=" * 65)

    # Load labeled training data.
    df = pd.read_csv(DATA_DIR / "train_test.csv")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    # Exclude records without a usable target.
    df = df.dropna(subset=[TARGET, "date"]).copy()

    if (df[TARGET] <= 0).any():
        raise ValueError("Non-positive target values found.")

    # Chronological holdout.
    train_df = df[df["date"] < VALIDATION_START].copy()
    valid_df = df[df["date"] >= VALIDATION_START].copy()

    if train_df.empty or valid_df.empty:
        raise ValueError("Training or validation split is empty.")

    X_train = prepare_features(train_df)
    X_valid = prepare_features(valid_df)

    y_train = train_df[TARGET]
    y_valid = valid_df[TARGET]

    print("\n1. CHRONOLOGICAL SPLIT")
    print("Training period:",
          train_df["date"].min().date(), "to",
          train_df["date"].max().date())
    print("Validation period:",
          valid_df["date"].min().date(), "to",
          valid_df["date"].max().date())
    print("Training records:", len(train_df))
    print("Validation records:", len(valid_df))

    # Compare candidate models.
    print("\n2. MODEL COMPARISON")

    results = []
    best_name = None
    best_mae = float("inf")

    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_valid)

        mae = mean_absolute_error(y_valid, predictions)
        rmse = np.sqrt(mean_squared_error(y_valid, predictions))
        r2 = r2_score(y_valid, predictions)

        results.append({
            "model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        print(
            f"{name:25s} "
            f"MAE={mae:10.2f} "
            f"RMSE={rmse:10.2f} "
            f"R2={r2:8.4f}"
        )

        if mae < best_mae:
            best_mae = mae
            best_name = name

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\nBest validation model:", best_name)

    # Retrain the selected model on every labeled record.
    print("\n3. FINAL MODEL TRAINING")

    final_model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", build_models()[best_name]),
    ])

    X_all = prepare_features(df)
    y_all = df[TARGET]

    final_model.fit(X_all, y_all)

    model_path = MODEL_DIR / "freight_rate_model.joblib"
    joblib.dump(final_model, model_path)

    # Predict all 12,000 validation records.
    print("\n4. VALIDATION DATASET PREDICTIONS")

    validation = pd.read_csv(DATA_DIR / "validation.csv")
    template = pd.read_csv(
        DATA_DIR / "validation_predictions_template.csv"
    )

    if validation["load_id"].duplicated().any():
        raise ValueError("Duplicate IDs in validation.csv.")

    if template["load_id"].duplicated().any():
        raise ValueError("Duplicate IDs in prediction template.")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation and template IDs do not match.")

    validation_features = prepare_features(validation)
    validation_predictions = final_model.predict(validation_features)

    prediction_map = pd.DataFrame({
        "load_id": validation["load_id"],
        "predicted_rate": np.maximum(validation_predictions, 0.01),
    })

    output = template[["load_id"]].merge(
        prediction_map,
        on="load_id",
        how="left",
        validate="one_to_one",
    )

    if output["predicted_rate"].isna().any():
        raise ValueError("Some validation predictions are missing.")

    output.to_csv(
        ROOT / "validation_predictions.csv",
        index=False,
    )

    print("Validation predictions:", len(output))

    # Predict all December chart inputs.
    print("\n5. DECEMBER CHART PREDICTIONS")

    december_path = DATA_DIR / "december_chart_inputs.csv"
    december = pd.read_csv(december_path)

    december_features = prepare_features(december)
    december_predictions = final_model.predict(december_features)

    december["predicted_rate"] = np.maximum(
        december_predictions, 0.01
    )

    december.to_csv(december_path, index=False)

    print("December predictions:", len(december))

    # Save experiment metadata.
    metadata = {
        "selected_model": best_name,
        "validation_start": str(VALIDATION_START.date()),
        "training_records": int(len(train_df)),
        "validation_records": int(len(valid_df)),
        "final_training_records": int(len(df)),
        "validation_mae": float(best_mae),
        "features": FEATURES,
    }

    with open(OUTPUT_DIR / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n6. SAVED FILES")
    print("Model:", model_path.relative_to(ROOT))
    print("Comparison:", "outputs/model_comparison.csv")
    print("Metadata:", "outputs/training_metadata.json")
    print("Validation:", "validation_predictions.csv")
    print("December:", "data/december_chart_inputs.csv")

    print("\nTraining and prediction completed.")


if __name__ == "__main__":
    main()
