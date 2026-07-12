"""
Bank Customer Churn Prediction
================================
Dataset : Bank Customer1.csv (10,000 customers)
Target  : churn (1 = customer left the bank, 0 = customer stayed)

Pipeline:
    1. EDA (structure, missing values, distributions, correlations)
    2. Data cleaning (drop identifier, impute missing values, dedupe)
    3. Train/test split (80/20, stratified) BEFORE any resampling
    4. SMOTE applied ONLY inside the training fold (via imblearn Pipeline)
       -> the test set is never touched by SMOTE or fit on preprocessing
          statistics from the test set, so there is no data leakage.
    5. Three models: Logistic Regression, Random Forest, XGBoost
       (Logistic Regression is used instead of Linear Regression because
       churn is a binary classification target, not a continuous one.)
    6. Evaluation + comparison + plots for the presentation
"""

import os
import warnings
from typing import cast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
DATA_PATH = "Bank Customer1.csv"
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

TARGET = "churn"
ID_COL = "customer_id"
NUMERIC_FEATURES = [
    "credit_score", "age", "tenure", "balance", "products_number", "estimated_salary"
]
BINARY_FEATURES = ["credit_card", "active_member"]
CATEGORICAL_FEATURES = ["gender", "country"]


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded '{path}' -> {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- Missing values ---")
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    print(pd.DataFrame({"missing": missing, "pct": missing_pct}).query("missing > 0"))

    print(f"\n--- Duplicate rows: {df.duplicated().sum()} ---")

    print("\n--- Numeric summary ---")
    print(df[NUMERIC_FEATURES + BINARY_FEATURES].describe().T)

    print("\n--- Target balance (churn) ---")
    print(df[TARGET].value_counts(normalize=True).rename("proportion"))

    # Churn distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x=TARGET, data=df, palette=["#4C72B0", "#C44E52"])
    plt.title("Churn Distribution")
    plt.xlabel("Churn (0 = Stayed, 1 = Left)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/01_churn_distribution.png", dpi=150)
    plt.close()

    # Numeric feature distributions by churn
    _, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flatten(), NUMERIC_FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, element="step")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/02_numeric_distributions.png", dpi=150)
    plt.close()

    # Correlation heatmap (numeric features only)
    plt.figure(figsize=(8, 6))
    corr_columns = NUMERIC_FEATURES + BINARY_FEATURES + [TARGET]
    corr = df[corr_columns].corr()  # type: ignore[reportCallIssue]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/03_correlation_heatmap.png", dpi=150)
    plt.close()

    # Categorical features vs churn
    _, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.barplot(data=df, x="country", y=TARGET, ax=axes[0], errorbar=None)
    axes[0].set_title("Churn Rate by Country")
    sns.barplot(data=df, x="gender", y=TARGET, ax=axes[1], errorbar=None)
    axes[1].set_title("Churn Rate by Gender")
    sns.barplot(data=df, x="active_member", y=TARGET, ax=axes[2], errorbar=None)
    axes[2].set_title("Churn Rate by Active Member")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/04_categorical_vs_churn.png", dpi=150)
    plt.close()

    print(f"\nEDA plots saved to '{PLOTS_DIR}/'")


# ---------------------------------------------------------------------------
# 3. DATA CLEANING
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # customer_id is a unique identifier, not predictive -> drop
    df = df.drop(columns=[ID_COL])

    # remove exact duplicate records
    before = len(df)
    df = df.drop_duplicates()
    print(f"\nDropped {before - len(df)} duplicate rows")

    # sanity-clip out-of-range values that would indicate bad data entry
    valid_age = df["age"].isna() | df["age"].between(18, 100)
    valid_credit_score = df["credit_score"].isna() | df["credit_score"].between(300, 900)
    df = df[valid_age & valid_credit_score]  # type: ignore[reportAssignmentType]

    # NOTE: missing-value imputation is deliberately NOT done here.
    # It is done inside the modeling Pipeline (fit on train, applied to
    # test) so that imputation statistics never leak information from
    # the test set into training.

    print(f"Cleaned dataset shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 4. PREPROCESSING
# ---------------------------------------------------------------------------
def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("bin", binary_pipeline, BINARY_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    return list(preprocessor.get_feature_names_out())


# ---------------------------------------------------------------------------
# 5. MODEL TRAINING & EVALUATION
# ---------------------------------------------------------------------------
def build_models() -> dict:
    """Each entry: name -> (needs_scaling, estimator)"""
    return {
        "Logistic Regression": (
            True,
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "Random Forest": (
            False,
            RandomForestClassifier(
                n_estimators=300, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE
            ),
        ),
        "XGBoost": (
            False,
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.1,
                max_depth=5,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }


def evaluate_model(name, pipeline, X_test, y_test) -> tuple[dict, np.ndarray, np.ndarray]:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_proba),
    }

    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))
    print(f"ROC AUC: {metrics['ROC_AUC']:.4f}")

    return metrics, y_pred, y_proba


def plot_confusion_matrices(names, y_test, preds_by_model):
    _, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4))
    for ax, name in zip(axes, names):
        cm = confusion_matrix(y_test, preds_by_model[name])
        ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"]).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/05_confusion_matrices.png", dpi=150)
    plt.close()


def plot_roc_curves(names, y_test, probas_by_model):
    plt.figure(figsize=(6, 5))
    for name in names:
        fpr, tpr, _ = roc_curve(y_test, probas_by_model[name])
        auc = roc_auc_score(y_test, probas_by_model[name])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/06_roc_curves.png", dpi=150)
    plt.close()


def plot_feature_importance(name, pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names(preprocessor)
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        title = f"{name} - Feature Importance"
    elif hasattr(classifier, "coef_"):
        importances = classifier.coef_[0]
        title = f"{name} - Coefficients"
    else:
        return

    order = np.argsort(np.abs(importances))[::-1][:15]
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances[order], y=np.array(feature_names)[order], orient="h")
    plt.title(title)
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"{PLOTS_DIR}/07_{safe_name}_importance.png", dpi=150)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    ax = results_df[metrics].plot(kind="bar", figsize=(9, 5))
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison")
    ax.set_xticklabels(results_df.index, rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/08_model_comparison.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    run_eda(df)
    df = clean_data(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Split BEFORE any resampling / imputation fitting -> avoids leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train = cast(pd.DataFrame, X_train)
    X_test = cast(pd.DataFrame, X_test)
    y_train = cast(pd.Series, y_train)
    y_test = cast(pd.Series, y_test)
    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print("Train churn rate:", y_train.mean().round(4))
    print("Test churn rate: ", y_test.mean().round(4))

    models = build_models()
    results = []
    preds_by_model, probas_by_model = {}, {}

    for name, (needs_scaling, clf) in models.items():
        preprocessor = build_preprocessor(scale_numeric=needs_scaling)

        # SMOTE lives inside the pipeline: on .fit() it resamples ONLY the
        # training data passed in; on .predict()/.predict_proba() it is a
        # no-op, so the test set stays completely untouched (no leakage).
        pipeline = ImbPipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", clf),
        ])

        pipeline.fit(X_train, y_train)

        metrics, y_pred, y_proba = evaluate_model(name, pipeline, X_test, y_test)
        results.append(metrics)
        preds_by_model[name] = y_pred
        probas_by_model[name] = y_proba

        # 5-fold CV on the training set only, as a robustness check
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        print(f"5-fold CV ROC AUC (train only): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

        plot_feature_importance(name, pipeline)

    results_df = pd.DataFrame(results).set_index("Model").round(4)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (held-out 20% test set)")
    print("=" * 70)
    print(results_df)

    best_model = results_df["ROC_AUC"].idxmax()
    print(f"\nBest model by ROC AUC: {best_model}")

    names = list(models.keys())
    plot_confusion_matrices(names, y_test, preds_by_model)
    plot_roc_curves(names, y_test, probas_by_model)
    plot_model_comparison(results_df)

    print(f"\nAll plots saved to '{PLOTS_DIR}/'")


if __name__ == "__main__":
    main()
