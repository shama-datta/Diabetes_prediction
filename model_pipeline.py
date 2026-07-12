"""
model_pipeline.py
------------------
Replicates the EDA -> preprocessing -> feature engineering -> model training
pipeline from the original diabetes-prediction notebook, and exposes:

  - train_and_save(csv_path, model_dir): runs the full pipeline, evaluates
    Logistic Regression / KNN / CART / Random Forest / SVM / Gradient
    Boosting ("XGB") / LightGBM with 10-fold CV, and persists the best
    model + preprocessing artifacts to disk.

  - load_artifacts(model_dir): loads the persisted model + preprocessing
    artifacts for use in the Flask app (visualization & live prediction).

  - engineer_features(raw_dict): takes a single raw patient record (the
    8 original clinical fields) and reproduces the same feature engineering
    used at training time (BMI/Glucose/Insulin category bucketing + one-hot
    encoding + RobustScaler), so a live form submission can be scored with
    the trained model.

Run directly (`python model_pipeline.py`) to (re)train and cache the model.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report,
)

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

warnings.simplefilter(action="ignore")

RAW_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_NAN_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

CATEGORICAL_DUMMY_COLUMNS = [
    "NewBMI_Obesity 1", "NewBMI_Obesity 2", "NewBMI_Obesity 3",
    "NewBMI_Overweight", "NewBMI_Underweight",
    "NewInsulinScore_Normal",
    "NewGlucose_Low", "NewGlucose_Normal", "NewGlucose_Overweight", "NewGlucose_Secret",
]


# --------------------------------------------------------------------------
# Feature engineering helpers (shared between training + single-record scoring)
# --------------------------------------------------------------------------

def _bmi_bucket(bmi):
    if bmi < 18.5:
        return "Underweight"
    if bmi <= 24.9:
        return "Normal"
    if bmi <= 29.9:
        return "Overweight"
    if bmi <= 34.9:
        return "Obesity 1"
    if bmi <= 39.9:
        return "Obesity 2"
    return "Obesity 3"


def _insulin_bucket(insulin):
    return "Normal" if 16 <= insulin <= 166 else "Abnormal"


def _glucose_bucket(glucose):
    if glucose <= 70:
        return "Low"
    if glucose <= 99:
        return "Normal"
    if glucose <= 126:
        return "Overweight"  # matches original notebook's (unusual) labeling
    return "Secret"


def median_target(df, var):
    temp = df[df[var].notnull()]
    temp = temp[[var, "Outcome"]].groupby(["Outcome"])[[var]].median().reset_index()
    return temp


# --------------------------------------------------------------------------
# Training pipeline
# --------------------------------------------------------------------------

def _load_and_clean(csv_path):
    df = pd.read_csv(csv_path)

    # Treat biologically-impossible zeros as missing
    df[ZERO_AS_NAN_COLS] = df[ZERO_AS_NAN_COLS].replace(0, np.nan)

    # Median imputation, grouped by Outcome
    columns = df.columns.drop("Outcome")
    for col in columns:
        med = median_target(df, col)
        df.loc[(df["Outcome"] == 0) & (df[col].isnull()), col] = med[col][0]
        df.loc[(df["Outcome"] == 1) & (df[col].isnull()), col] = med[col][1]

    # Cap Insulin outliers using IQR
    q1, q3 = df.Insulin.quantile(0.25), df.Insulin.quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    df.loc[df["Insulin"] > upper, "Insulin"] = upper

    # Multivariate outlier removal via LOF
    lof = LocalOutlierFactor(n_neighbors=10)
    lof.fit_predict(df)
    scores = lof.negative_outlier_factor_
    threshold = np.sort(scores)[7]
    df = df[scores > threshold].reset_index(drop=True)

    return df


def _engineer(df):
    df = df.copy()
    df["NewBMI"] = df["BMI"].apply(_bmi_bucket)
    df["NewInsulinScore"] = df.apply(lambda r: _insulin_bucket(r["Insulin"]), axis=1)
    df["NewGlucose"] = df["Glucose"].apply(_glucose_bucket)

    df = pd.get_dummies(df, columns=["NewBMI", "NewInsulinScore", "NewGlucose"], drop_first=True)

    # Ensure every expected dummy column exists (rare categories may be absent
    # in a given fold / sample)
    for col in CATEGORICAL_DUMMY_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    return df


def train_and_save(csv_path="data/diabetes.csv", model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)

    df_clean = _load_and_clean(csv_path)
    df_fe = _engineer(df_clean)

    y = df_fe["Outcome"]
    categorical_df = df_fe[CATEGORICAL_DUMMY_COLUMNS]
    X_numeric = df_fe.drop(columns=["Outcome"] + CATEGORICAL_DUMMY_COLUMNS)
    numeric_cols = list(X_numeric.columns)

    scaler = RobustScaler().fit(X_numeric)
    X_numeric_scaled = pd.DataFrame(scaler.transform(X_numeric), columns=numeric_cols, index=X_numeric.index)

    X = pd.concat([X_numeric_scaled, categorical_df], axis=1)
    feature_columns = list(X.columns)

    # ---- Candidate models (base configs), 10-fold CV accuracy ----
    candidates = [
        ("Logistic Regression", LogisticRegression(random_state=12345, max_iter=1000)),
        ("KNN", KNeighborsClassifier()),
        ("Decision Tree (CART)", DecisionTreeClassifier(random_state=12345)),
        ("Random Forest", RandomForestClassifier(
            random_state=12345, n_estimators=500, max_depth=8, max_features=7, min_samples_split=2)),
        ("SVM", SVC(gamma="auto", probability=True, random_state=12345)),
        ("Gradient Boosting (XGB)", GradientBoostingClassifier(
            random_state=12345, learning_rate=0.1, max_depth=5, min_samples_split=0.1,
            n_estimators=100, subsample=1.0)),
    ]
    if HAS_LGBM:
        candidates.append((
            "LightGBM",
            LGBMClassifier(random_state=12345, learning_rate=0.01, max_depth=3, n_estimators=1000, verbosity=-1),
        ))

    cv_summary = []
    fitted_models = {}
    for name, model in candidates:
        scores = cross_val_score(model, X, y, cv=10, scoring="accuracy")
        cv_summary.append({"model": name, "cv_mean_accuracy": float(scores.mean()), "cv_std": float(scores.std())})
        model.fit(X, y)
        fitted_models[name] = model

    # Pick the best model by mean CV accuracy
    best = max(cv_summary, key=lambda r: r["cv_mean_accuracy"])
    best_name = best["model"]
    best_model = fitted_models[best_name]

    # Hold-out evaluation for reporting (metrics displayed in the app)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12345, stratify=y)
    holdout_model = type(best_model)(**best_model.get_params())
    holdout_model.fit(X_train, y_train)
    y_pred = holdout_model.predict(X_test)
    y_proba = holdout_model.predict_proba(X_test)[:, 1] if hasattr(holdout_model, "predict_proba") else None

    metrics = {
        "best_model": best_name,
        "holdout_accuracy": float(accuracy_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None,
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "cv_summary": sorted(cv_summary, key=lambda r: -r["cv_mean_accuracy"]),
        "n_samples_after_cleaning": int(len(df_clean)),
        "n_features": int(len(feature_columns)),
    }

    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=feature_columns).sort_values(ascending=False)
        metrics["feature_importance"] = importances.round(4).to_dict()

    # ---- Persist artifacts ----
    joblib.dump(best_model, os.path.join(model_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(numeric_cols, os.path.join(model_dir, "numeric_cols.pkl"))
    joblib.dump(feature_columns, os.path.join(model_dir, "feature_columns.pkl"))
    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Also persist the cleaned (pre-scaling) dataframe for the visualization page
    df_clean.to_csv(os.path.join(model_dir, "cleaned_data.csv"), index=False)

    return metrics


# --------------------------------------------------------------------------
# Loading + single-record scoring for the live app
# --------------------------------------------------------------------------

def load_artifacts(model_dir="models"):
    model = joblib.load(os.path.join(model_dir, "model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    numeric_cols = joblib.load(os.path.join(model_dir, "numeric_cols.pkl"))
    feature_columns = joblib.load(os.path.join(model_dir, "feature_columns.pkl"))
    with open(os.path.join(model_dir, "metrics.json")) as f:
        metrics = json.load(f)
    return {
        "model": model,
        "scaler": scaler,
        "numeric_cols": numeric_cols,
        "feature_columns": feature_columns,
        "metrics": metrics,
    }


def engineer_features(raw, artifacts):
    """Turn a single raw patient record (dict with RAW_COLUMNS keys) into the
    fully-engineered, scaled feature row the trained model expects."""
    row = {col: float(raw[col]) for col in RAW_COLUMNS}

    bmi_bucket = _bmi_bucket(row["BMI"])
    insulin_bucket = _insulin_bucket(row["Insulin"])
    glucose_bucket = _glucose_bucket(row["Glucose"])

    numeric_cols = artifacts["numeric_cols"]
    numeric_row = pd.DataFrame([[row[c] for c in numeric_cols]], columns=numeric_cols)
    scaled = pd.DataFrame(
        artifacts["scaler"].transform(numeric_row), columns=numeric_cols
    )

    dummy_row = {c: 0 for c in CATEGORICAL_DUMMY_COLUMNS}
    bmi_col = f"NewBMI_{bmi_bucket}"
    if bmi_col in dummy_row:
        dummy_row[bmi_col] = 1
    ins_col = f"NewInsulinScore_{insulin_bucket}"
    if ins_col in dummy_row:
        dummy_row[ins_col] = 1
    gluc_col = f"NewGlucose_{glucose_bucket}"
    if gluc_col in dummy_row:
        dummy_row[gluc_col] = 1

    full_row = pd.concat([scaled, pd.DataFrame([dummy_row])], axis=1)
    full_row = full_row[artifacts["feature_columns"]]

    return full_row, {
        "bmi_bucket": bmi_bucket,
        "insulin_bucket": insulin_bucket,
        "glucose_bucket": glucose_bucket,
    }


def predict_one(raw, artifacts):
    row, buckets = engineer_features(raw, artifacts)
    model = artifacts["model"]
    pred = int(model.predict(row)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(row)[0][pred])
    return {
        "prediction": pred,
        "label": "Diabetes Present" if pred == 1 else "Diabetes Absent",
        "confidence": proba,
        "buckets": buckets,
    }


if __name__ == "__main__":
    m = train_and_save()
    print(json.dumps({k: v for k, v in m.items() if k not in ("feature_importance", "roc_curve")}, indent=2))
