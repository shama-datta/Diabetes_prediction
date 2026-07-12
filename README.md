# Diabetes Insight Dashboard

An interactive Flask web app for exploring the Pima Indians Diabetes dataset,
training/comparing classification models, and validating new patient records
against the trained model — built on top of the original notebook's EDA and
modeling pipeline.

## Features

- **Data Visualization** — histogram, count plot, boxplot, KDE (violin),
  scatter plot, pie chart, FacetGrid, stacked area, mean-by-outcome bar,
  and correlation heatmap, all rendered with Plotly and driven by dropdown
  controls. Includes an Age-range filter, an "Outcome" color toggle, and CSV
  upload so you can visualize your own dataset.
- **Model Training** — reproduces the notebook's pipeline (zero→NaN cleanup,
  Outcome-grouped median imputation, IQR capping on Insulin, LOF-based
  outlier removal, BMI/Glucose/Insulin bucket features, one-hot encoding,
  RobustScaler) and runs 10-fold cross-validation across Logistic
  Regression, KNN, Decision Tree, Random Forest, SVM, Gradient Boosting, and
  LightGBM, automatically selecting the best performer. Shows CV comparison,
  ROC curve, confusion matrix, feature importance, and a classification
  report.
- **Validation** — a form for the 8 raw clinical fields; the app applies the
  exact same feature engineering + scaling used at training time and returns
  a "Diabetes Present / Absent" prediction with a confidence score.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

On first run, go to **Model Training → Train model** to fit and cache the
model (artifacts are saved to `models/`). After that, the **Validation**
page becomes available.

## Project structure

```
diabetes_app/
├── app.py                 # Flask routes
├── model_pipeline.py      # Preprocessing, feature engineering, training, scoring
├── data/diabetes.csv      # Default bundled dataset
├── models/                # Saved model + scaler + metrics (created after training)
├── uploads/                # User-uploaded CSVs (created on demand)
├── static/css/style.css   # Theme (navy / teal / purple / orange)
├── static/js/main.js
└── templates/
    ├── base.html
    ├── index.html          # Overview
    ├── visualize.html      # Data Visualization
    ├── train.html          # Model Training
    └── validate.html       # Validation
```

## Notes

- Uploading a new CSV on the Visualization page only affects charts — model
  training always uses `data/diabetes.csv` to keep the pipeline consistent
  with the engineered feature set. Retrain from a different file by
  replacing `data/diabetes.csv` and clicking "Retrain model".
- The classifier list, hyperparameters, and feature-engineering rules mirror
  the original notebook (`diabetes-prediction.ipynb`) as closely as possible.
