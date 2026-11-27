"""
ML Assignment 2 - UCI Adult Census Income Classification
Run: python main.py
Downloads the dataset through ucimlrepo, preprocesses it without leakage,
trains five classifiers, evaluates them, and saves all deliverables.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
OUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country"
]

def load_data():
    print("Downloading UCI Adult dataset...")
    dataset = fetch_ucirepo(id=2)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    # Standardize target column and clean whitespace / '?' missing markers.
    X.columns = [str(c).strip().lower().replace("_", "-") for c in X.columns]
    X = X.rename(columns={"education-num": "education-num",
                          "native-country": "native-country"})
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype("object").map(
            lambda v: v.strip() if isinstance(v, str) else v
        )
        X[col] = X[col].replace({"?": np.nan, "": np.nan})
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = y.astype(str).str.strip().str.replace(".", "", regex=False)
    y = y.map({"<=50K": 0, ">50K": 1})
    valid = y.notna()
    X, y = X.loc[valid].copy(), y.loc[valid].astype(int)
    return X, y

def main():
    X, y = load_data()
    print(f"Raw shape: {X.shape}; target classes: {y.value_counts().to_dict()}")

    # Duplicate handling: remove exact duplicate predictor + target rows.
    combined = X.copy()
    combined["income_target"] = y
    duplicate_count = int(combined.duplicated().sum())
    combined = combined.drop_duplicates().reset_index(drop=True)
    y = combined.pop("income_target").astype(int)
    X = combined

    missing_before = X.isna().sum()
    missing_before.to_csv(OUT_DIR / "missing_values_before.csv", header=["missing_count"])
    class_counts = y.value_counts().sort_index()
    class_distribution = pd.DataFrame({
        "class": ["<=50K", ">50K"],
        "count": [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    })
    class_distribution.to_csv(OUT_DIR / "class_distribution.csv", index=False)

    # Identify columns from the actual data types.
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical = X.select_dtypes(include=np.number).columns.tolist()

    # Split first. All imputers, encoders and scalers are fitted only on training data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numerical),
        ("categorical", categorical_pipe, categorical)
    ], remainder="drop")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=18, min_samples_split=10, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=7, weights="distance", n_jobs=-1
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=22, min_samples_split=5,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }

    # Fit preprocessing once on training set; transform the holdout set unchanged.
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")

    records = []
    fitted = {}
    for name, estimator in models.items():
        print(f"Training {name}...")
        estimator.fit(X_train_t, y_train)
        predictions = estimator.predict(X_test_t)
        probabilities = estimator.predict_proba(X_test_t)[:, 1]
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "AUC": roc_auc_score(y_test, probabilities),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "MCC": matthews_corrcoef(y_test, predictions)
        }
        records.append(row)
        fitted[name] = estimator
        safe_name = name.lower().replace(" ", "_").replace("-", "")
        joblib.dump(estimator, MODEL_DIR / f"{safe_name}.joblib")
        (OUT_DIR / f"{safe_name}_classification_report.txt").write_text(
            classification_report(y_test, predictions, target_names=["<=50K", ">50K"]),
            encoding="utf-8"
        )

    results = pd.DataFrame(records).sort_values("AUC", ascending=False)
    results.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    winner = results.iloc[0]["Model"]

    # Visualizations: all six metrics in a single grouped bar chart.
    metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ax = results.set_index("Model")[metrics].plot(
        kind="bar", figsize=(13, 7), ylim=(-1, 1), rot=18
    )
    ax.set_title("Classification Model Comparison - UCI Adult Dataset")
    ax.set_ylabel("Metric score")
    ax.set_xlabel("Model")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "all_metrics_comparison.png", dpi=180)
    plt.close()

    # Class distribution chart.
    ax = class_distribution.set_index("class")["count"].plot(
        kind="bar", figsize=(7, 5), rot=0
    )
    ax.set_title("Target Class Distribution")
    ax.set_xlabel("Annual income class")
    ax.set_ylabel("Number of records")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=180)
    plt.close()

    # Export holdout rows as requested test data, preserving raw feature values.
    test_export = X_test.copy()
    test_export["income"] = y_test.map({0: "<=50K", 1: ">50K"})
    test_export.to_csv(ROOT / "test_data.csv", index=False)

    # Machine-generated concise observations for README/report.
    observations = []
    for _, r in results.iterrows():
        observations.append(
            f"| {r['Model']} | Accuracy {r['Accuracy']:.4f}, AUC {r['AUC']:.4f}, "
            f"F1 {r['F1']:.4f}, MCC {r['MCC']:.4f}. "
            f"Interpretation: {'strongest AUC in this experiment' if r['Model'] == winner else 'compare precision/recall and MCC with the leading model'} |"
        )
    obs_text = "\n".join(observations)
    summary = f"""# Experiment results (generated by main.py)

- Records after duplicate removal: {len(X):,}
- Predictor features: {X.shape[1]}
- Exact duplicate rows removed: {duplicate_count:,}
- Train records: {len(X_train):,}; test records: {len(X_test):,}
- Random seed: {RANDOM_STATE}; split: 80:20 with stratification
- Missing values before imputation: {int(missing_before.sum()):,}
- Positive class: >50K (label 1)
- Overall winner by holdout AUC: **{winner}**

## Model metrics

{results.to_markdown(index=False, floatfmt=".4f")}

## Observations

| Model | Observation |
|---|---|
{obs_text}

Winner is selected by AUC; also inspect F1 and MCC because the target classes are imbalanced.
"""
    (ROOT / "RESULTS.md").write_text(summary, encoding="utf-8")
    print("\nMODEL COMPARISON\n", results.to_string(index=False))
    print(f"\nWinner by AUC: {winner}")
    print("\nFiles created: test_data.csv, RESULTS.md, outputs/*.png, outputs/*.csv, model/*.joblib")

if __name__ == "__main__":
    main()
