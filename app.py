"""
Diabetes Prediction Dashboard — Flask Application
==================================================
Routes:
  /                     Home / overview
  /visualize            Interactive data visualization (Plotly)
  /train                Trigger / inspect model training & comparison
  /validate             Live prediction form + result

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from werkzeug.utils import secure_filename

import model_pipeline as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "diabetes-dashboard-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload cap

# Professional theme palette used across charts
THEME_COLORS = {
    "teal": "#0d9488",
    "navy": "#1e3a5f",
    "purple": "#7c3aed",
    "orange": "#f97316",
    "slate": "#64748b",
}
DISCRETE_PALETTE = ["#0d9488", "#f97316", "#7c3aed", "#1e3a5f", "#64748b", "#e11d48"]
CONTINUOUS_SCALE = "Teal"

RAW_COLUMNS = mp.RAW_COLUMNS
NUMERIC_ALL_COLUMNS = RAW_COLUMNS + ["Outcome"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def get_active_dataset_path():
    """Returns the currently active dataset path (uploaded file takes
    priority over the bundled default)."""
    from flask import session
    custom = session.get("active_dataset")
    if custom and os.path.exists(custom):
        return custom
    return DATA_PATH


def load_dataframe():
    path = get_active_dataset_path()
    df = pd.read_csv(path)
    return df


def artifacts_available():
    return os.path.exists(os.path.join(MODEL_DIR, "model.pkl"))


def get_artifacts():
    return mp.load_artifacts(MODEL_DIR)


def fig_to_json(fig):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1e293b"),
        margin=dict(l=40, r=30, t=60, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# --------------------------------------------------------------------------
# Routes: Home
# --------------------------------------------------------------------------

@app.route("/")
def home():
    df = load_dataframe()
    stats = {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "positive_pct": round((df["Outcome"].sum() / len(df)) * 100, 1) if "Outcome" in df.columns else None,
        "columns": list(df.columns),
    }
    trained = artifacts_available()
    best_model_name, holdout_acc = None, None
    if trained:
        m = get_artifacts()["metrics"]
        best_model_name = m.get("best_model")
        holdout_acc = round(m.get("holdout_accuracy", 0) * 100, 1)
    return render_template(
        "index.html", stats=stats, trained=trained,
        best_model_name=best_model_name, holdout_acc=holdout_acc,
    )


# --------------------------------------------------------------------------
# Routes: Visualization
# --------------------------------------------------------------------------

@app.route("/visualize", methods=["GET"])
def visualize():
    df = load_dataframe()
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    all_cols = list(df.columns)
    return render_template(
        "visualize.html",
        numeric_cols=numeric_cols,
        all_cols=all_cols,
        row_count=len(df),
    )


@app.route("/api/chart", methods=["POST"])
def api_chart():
    """Builds a Plotly figure server-side based on user-selected chart type
    and filters, returns the figure as JSON for Plotly.js to render."""
    payload = request.get_json(force=True)
    chart_type = payload.get("chart_type", "histogram")
    x_col = payload.get("x_col")
    y_col = payload.get("y_col")
    color_by_outcome = payload.get("color_by_outcome", True)
    age_range = payload.get("age_range")

    df = load_dataframe()

    # Apply optional Age range filter
    if age_range and "Age" in df.columns:
        lo, hi = age_range
        df = df[(df["Age"] >= lo) & (df["Age"] <= hi)]

    color_arg = None
    if color_by_outcome and "Outcome" in df.columns:
        df = df.copy()
        df["Outcome"] = df["Outcome"].map({0: "Absent", 1: "Present"})
        color_arg = "Outcome"

    color_map = {"Absent": THEME_COLORS["teal"], "Present": THEME_COLORS["orange"]}

    try:
        if chart_type == "histogram":
            fig = px.histogram(df, x=x_col, color=color_arg, barmode="overlay",
                                opacity=0.75, nbins=30, color_discrete_map=color_map,
                                title=f"Distribution of {x_col}")
        elif chart_type == "countplot":
            fig = px.histogram(df, x=x_col, color=color_arg, barmode="group",
                                color_discrete_map=color_map, title=f"Count of {x_col}")
        elif chart_type == "boxplot":
            fig = px.box(df, x=color_arg if color_arg else None, y=x_col,
                         color=color_arg, color_discrete_map=color_map,
                         points="outliers", title=f"Boxplot of {x_col}")
        elif chart_type == "kde":
            # Plotly has no native KDE - approximate with a smoothed violin
            fig = px.violin(df, x=color_arg if color_arg else None, y=x_col,
                            color=color_arg, color_discrete_map=color_map, box=True,
                            points=False, title=f"Density (violin) of {x_col}")
        elif chart_type == "scatterplot":
            fig = px.scatter(df, x=x_col, y=y_col, color=color_arg,
                             color_discrete_map=color_map, opacity=0.75,
                             title=f"{x_col} vs {y_col}")
        elif chart_type == "pie":
            counts = df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "count"]
            fig = px.pie(counts, names=x_col, values="count",
                        color_discrete_sequence=DISCRETE_PALETTE,
                        title=f"Share of {x_col}", hole=0.35)
        elif chart_type == "facetgrid":
            fig = px.histogram(df, x=x_col, color=color_arg, facet_col="Outcome" if "Outcome" in df.columns else None,
                               color_discrete_map=color_map, title=f"{x_col} by Outcome (Facet)")
        elif chart_type == "stackplot":
            bins = pd.cut(df[x_col], bins=8)
            grouped = df.groupby([bins, "Outcome"] if "Outcome" in df.columns else [bins]).size().unstack(fill_value=0)
            fig = go.Figure()
            if "Outcome" in df.columns:
                for outcome_val, name, color in [(0, "Absent", THEME_COLORS["teal"]), (1, "Present", THEME_COLORS["orange"])]:
                    if outcome_val in grouped.columns:
                        fig.add_trace(go.Scatter(
                            x=[str(i) for i in grouped.index], y=grouped[outcome_val],
                            stackgroup="one", name=name, line=dict(color=color)))
            fig.update_layout(title=f"Stacked distribution of {x_col} by Outcome")
        elif chart_type == "correlation":
            corr = df.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=CONTINUOUS_SCALE,
                            title="Correlation Matrix", aspect="auto")
        elif chart_type == "barmean":
            grp = df.groupby("Outcome")[x_col].mean().reset_index() if "Outcome" in df.columns else None
            grp["Outcome"] = grp["Outcome"].map({0: "Absent", 1: "Present"}) if grp is not None and grp["Outcome"].dtype != object else grp["Outcome"]
            fig = px.bar(grp, x="Outcome", y=x_col, color="Outcome", color_discrete_map=color_map,
                        title=f"Mean {x_col} by Outcome")
        else:
            fig = px.histogram(df, x=x_col, color=color_arg, color_discrete_map=color_map)

        return jsonify({"ok": True, "figure": json.loads(fig_to_json(fig))})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/upload_dataset", methods=["POST"])
def upload_dataset():
    from flask import session
    file = request.files.get("dataset")
    if not file or file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("visualize"))
    filename = secure_filename(file.filename)
    if not filename.lower().endswith(".csv"):
        flash("Please upload a .csv file.", "error")
        return redirect(url_for("visualize"))
    save_path = os.path.join(UPLOAD_DIR, filename)
    file.save(save_path)
    try:
        pd.read_csv(save_path)
    except Exception as e:
        flash(f"Could not parse CSV: {e}", "error")
        return redirect(url_for("visualize"))
    session["active_dataset"] = save_path
    flash(f"Dataset '{filename}' loaded and active for visualization.", "success")
    return redirect(url_for("visualize"))


@app.route("/reset_dataset", methods=["POST"])
def reset_dataset():
    from flask import session
    session.pop("active_dataset", None)
    flash("Reverted to the default diabetes dataset.", "success")
    return redirect(url_for("visualize"))


# --------------------------------------------------------------------------
# Routes: Model Training
# --------------------------------------------------------------------------

@app.route("/train", methods=["GET"])
def train_page():
    trained = artifacts_available()
    metrics = get_artifacts()["metrics"] if trained else None
    return render_template("train.html", trained=trained, metrics=metrics)


@app.route("/train/run", methods=["POST"])
def train_run():
    try:
        metrics = mp.train_and_save(csv_path=DATA_PATH, model_dir=MODEL_DIR)
        flash("Model training complete.", "success")
    except Exception as e:
        flash(f"Training failed: {e}", "error")
    return redirect(url_for("train_page"))


@app.route("/api/feature_importance")
def api_feature_importance():
    if not artifacts_available():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400
    metrics = get_artifacts()["metrics"]
    fi = metrics.get("feature_importance")
    if not fi:
        return jsonify({"ok": False, "error": "Selected model has no feature importances."}), 400
    items = sorted(fi.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
        marker=dict(color=THEME_COLORS["teal"]),
    ))
    fig.update_layout(title="Feature Importance", xaxis_title="Importance", yaxis_title="")
    return jsonify({"ok": True, "figure": json.loads(fig_to_json(fig))})


@app.route("/api/cv_comparison")
def api_cv_comparison():
    if not artifacts_available():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400
    metrics = get_artifacts()["metrics"]
    cv = metrics["cv_summary"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[c["model"] for c in cv], y=[c["cv_mean_accuracy"] for c in cv],
        error_y=dict(type="data", array=[c["cv_std"] for c in cv]),
        marker=dict(color=DISCRETE_PALETTE * 2),
    ))
    fig.update_layout(title="10-Fold CV Accuracy by Model", yaxis_title="Accuracy", xaxis_title="")
    return jsonify({"ok": True, "figure": json.loads(fig_to_json(fig))})


@app.route("/api/roc_curve")
def api_roc_curve():
    if not artifacts_available():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400
    metrics = get_artifacts()["metrics"]
    roc = metrics.get("roc_curve")
    if not roc:
        return jsonify({"ok": False, "error": "ROC curve unavailable for this model."}), 400
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                              line=dict(color=THEME_COLORS["purple"], width=3),
                              name=f"AUC = {metrics['roc_auc']:.3f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                              line=dict(color="#cbd5e1", dash="dash"), name="Chance"))
    fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return jsonify({"ok": True, "figure": json.loads(fig_to_json(fig))})


@app.route("/api/confusion_matrix")
def api_confusion_matrix():
    if not artifacts_available():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400
    metrics = get_artifacts()["metrics"]
    cm = np.array(metrics["confusion_matrix"])
    labels = ["Absent", "Present"]
    fig = px.imshow(cm, text_auto=True, x=labels, y=labels,
                    color_continuous_scale=CONTINUOUS_SCALE,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    title="Confusion Matrix (Hold-out Test Set)")
    return jsonify({"ok": True, "figure": json.loads(fig_to_json(fig))})


# --------------------------------------------------------------------------
# Routes: Validation / Live Prediction
# --------------------------------------------------------------------------

@app.route("/validate", methods=["GET"])
def validate_page():
    trained = artifacts_available()
    return render_template("validate.html", trained=trained, result=None, form_values=None)


@app.route("/validate/predict", methods=["POST"])
def validate_predict():
    trained = artifacts_available()
    if not trained:
        flash("Please train the model first (Model Training tab).", "error")
        return redirect(url_for("train_page"))

    form_values = {}
    errors = []
    for col in RAW_COLUMNS:
        raw_val = request.form.get(col, "").strip()
        try:
            form_values[col] = float(raw_val)
        except ValueError:
            errors.append(f"'{col}' must be a number.")

    if errors:
        for e in errors:
            flash(e, "error")
        return render_template("validate.html", trained=trained, result=None, form_values=request.form)

    artifacts = get_artifacts()
    result = mp.predict_one(form_values, artifacts)

    return render_template("validate.html", trained=trained, result=result, form_values=form_values)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API version of prediction (used for AJAX submission without a
    full page reload)."""
    if not artifacts_available():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400
    payload = request.get_json(force=True)
    try:
        form_values = {col: float(payload[col]) for col in RAW_COLUMNS}
    except (KeyError, ValueError, TypeError):
        return jsonify({"ok": False, "error": "All 8 fields must be provided as numbers."}), 400

    artifacts = get_artifacts()
    result = mp.predict_one(form_values, artifacts)
    return jsonify({"ok": True, "result": result})


# --------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
