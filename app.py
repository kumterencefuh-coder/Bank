"""
Streamlit dashboard for the Bank Customer Churn project.

Reuses the data-loading / cleaning / preprocessing / model-building logic
from Code.py (single source of truth for the ML pipeline) and layers an
interactive UI on top of it for:
    - Data Overview (EDA)
    - Model Comparison (metrics, ROC curves, confusion matrices, importance)
    - Test on Sample (pick a held-out customer, compare model predictions)
    - Live What-If Prediction (enter a custom customer profile)
"""

import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from Code import (
    load_data,
    clean_data,
    build_preprocessor,
    build_models,
    get_feature_names,
    evaluate_model,
    NUMERIC_FEATURES,
    BINARY_FEATURES,
    TARGET,
    RANDOM_STATE,
    DATA_PATH,
)

st.set_page_config(page_title="Bank Churn Prediction", page_icon="🏦", layout="wide")
sns.set_theme(style="whitegrid")


def load_css(path: str = "style.css") -> None:
    with open(path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="app-hero">
            <h1>🏦 Bank Customer Churn Dashboard</h1>
            <p>Logistic Regression vs Random Forest vs XGBoost — trained with a leak-free SMOTE pipeline</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached data & model training (reuses Code.py's pipeline logic)
# ---------------------------------------------------------------------------
@st.cache_data
def get_raw_data() -> pd.DataFrame:
    return load_data(DATA_PATH)


@st.cache_data
def get_clean_data() -> pd.DataFrame:
    return clean_data(get_raw_data())


@st.cache_resource(show_spinner="Training Logistic Regression, Random Forest and XGBoost...")
def train_all_models():
    df = get_clean_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    fitted, results, preds, probas = {}, [], {}, {}

    for name, (needs_scaling, clf) in build_models().items():
        preprocessor = build_preprocessor(scale_numeric=needs_scaling)
        pipeline = ImbPipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", clf),
        ])
        pipeline.fit(X_train, y_train)

        metrics, y_pred, y_proba = evaluate_model(name, pipeline, X_test, y_test)
        fitted[name] = pipeline
        results.append(metrics)
        preds[name] = y_pred
        probas[name] = y_proba

    results_df = pd.DataFrame(results).set_index("Model").round(4)
    return {
        "fitted": fitted,
        "results_df": results_df,
        "X_test": X_test,
        "y_test": y_test,
        "preds": preds,
        "probas": probas,
    }


# ---------------------------------------------------------------------------
# Small numeric helpers (isolate the pandas-stub false positives to one spot)
# ---------------------------------------------------------------------------
def median_int(series) -> int:
    return int(series.median())  # type: ignore[reportArgumentType]


def median_float(series) -> float:
    return float(series.median())  # type: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# Plot helpers (return a Figure for st.pyplot instead of saving to disk)
# ---------------------------------------------------------------------------
def fig_churn_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.countplot(x=TARGET, data=df, palette=["#4C72B0", "#C44E52"], ax=ax)
    ax.set_xlabel("Churn (0 = Stayed, 1 = Left)")
    ax.set_title("Churn Distribution")
    fig.tight_layout()
    return fig


def fig_correlation_heatmap(df: pd.DataFrame):
    cols = NUMERIC_FEATURES + BINARY_FEATURES + [TARGET]
    corr = df[cols].corr()  # type: ignore[reportCallIssue]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig


def fig_numeric_distribution(df: pd.DataFrame, column: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x=column, hue=TARGET, kde=True, element="step", ax=ax)
    ax.set_title(f"{column} distribution by churn")
    fig.tight_layout()
    return fig


def fig_categorical_vs_churn(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sns.barplot(data=df, x="country", y=TARGET, ax=axes[0], errorbar=None)
    axes[0].set_title("Churn Rate by Country")
    sns.barplot(data=df, x="gender", y=TARGET, ax=axes[1], errorbar=None)
    axes[1].set_title("Churn Rate by Gender")
    sns.barplot(data=df, x="active_member", y=TARGET, ax=axes[2], errorbar=None)
    axes[2].set_title("Churn Rate by Active Member")
    fig.tight_layout()
    return fig


def fig_confusion_matrix(y_test, y_pred, title: str):
    fig, ax = plt.subplots(figsize=(4, 4))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_roc_curves(names, y_test, probas_by_model):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in names:
        fpr, tpr, _ = roc_curve(y_test, probas_by_model[name])
        auc = roc_auc_score(y_test, probas_by_model[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_feature_importance(name: str, pipeline):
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
        return None

    order = np.argsort(np.abs(importances))[::-1][:15]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.barplot(x=importances[order], y=np.array(feature_names)[order], orient="h", ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_metrics_bar(results_df: pd.DataFrame):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    results_df[metrics].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison")
    ax.set_xticklabels(results_df.index, rotation=0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Input-form helpers for the "what-if" prediction tab
# ---------------------------------------------------------------------------
def build_input_row(
    credit_score, country, gender, age, tenure, balance,
    products_number, credit_card, active_member, estimated_salary,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "credit_score": credit_score,
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products_number,
        "estimated_salary": estimated_salary,
        "credit_card": credit_card,
        "active_member": active_member,
        "gender": gender,
        "country": country,
    }])


def render_predictions(fitted_models: dict, input_row: pd.DataFrame):
    cols = st.columns(len(fitted_models))
    for col, (name, pipeline) in zip(cols, fitted_models.items()):
        proba = float(pipeline.predict_proba(input_row)[0, 1])
        risk_class = "high" if proba >= 0.5 else "low"
        risk_label = "Likely to churn" if proba >= 0.5 else "Likely to stay"
        with col:
            st.markdown(
                f"""
                <div class="risk-card {risk_class}">
                    <div class="model-name">{name}</div>
                    <div class="proba">{proba:.1%}</div>
                    <div class="risk-label">{risk_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------
def render_overview_tab(raw_df: pd.DataFrame, clean_df: pd.DataFrame):
    st.subheader("Raw data preview")
    st.dataframe(raw_df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Missing values (raw data)")
        missing = raw_df.isna().sum()
        missing = missing[missing > 0]
        missing.name = "missing_count"  # type: ignore[reportAttributeAccessIssue]
        st.dataframe(missing, use_container_width=True)
    with c2:
        st.subheader("Churn distribution")
        st.pyplot(fig_churn_distribution(clean_df))

    st.subheader("Correlation heatmap")
    st.pyplot(fig_correlation_heatmap(clean_df))

    st.subheader("Numeric feature distribution by churn")
    selected_col = st.selectbox("Feature", NUMERIC_FEATURES)
    st.pyplot(fig_numeric_distribution(clean_df, selected_col))

    st.subheader("Churn rate by category")
    st.pyplot(fig_categorical_vs_churn(clean_df))


def render_comparison_tab(bundle: dict):
    results_df = bundle["results_df"]

    st.subheader("Held-out test set metrics")
    st.dataframe(
        results_df.style.highlight_max(axis=0, color="#d4f7d4"),
        use_container_width=True,
    )
    st.pyplot(fig_metrics_bar(results_df))

    st.subheader("ROC curves")
    st.pyplot(fig_roc_curves(list(bundle["fitted"].keys()), bundle["y_test"], bundle["probas"]))

    st.subheader("Confusion matrix")
    cm_model = st.selectbox("Model", list(bundle["fitted"].keys()), key="cm_model")
    if cm_model is not None:
        st.pyplot(fig_confusion_matrix(bundle["y_test"], bundle["preds"][cm_model], cm_model))

    st.subheader("Feature importance / coefficients")
    fi_model = st.selectbox("Model", list(bundle["fitted"].keys()), key="fi_model")
    if fi_model is not None:
        fi_fig = fig_feature_importance(fi_model, bundle["fitted"][fi_model])
        if fi_fig is not None:
            st.pyplot(fi_fig)


def render_test_sample_tab(bundle: dict):
    st.subheader("Pick a held-out customer and compare model predictions to the actual outcome")

    X_test, y_test = bundle["X_test"], bundle["y_test"]
    test_indices = list(X_test.index)

    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = test_indices[0]

    b1, b2 = st.columns([1, 3])
    with b1:
        if st.button("🎲 Random customer"):
            st.session_state.sample_idx = random.choice(test_indices)
    with b2:
        st.session_state.sample_idx = st.selectbox(
            "Or choose a customer (row index from the test set)",
            options=test_indices,
            index=test_indices.index(st.session_state.sample_idx),
        )

    idx = st.session_state.sample_idx
    row = X_test.loc[[idx]]
    actual = int(y_test.loc[idx])

    st.write("**Customer profile**")
    st.dataframe(pd.DataFrame({"value": row.iloc[0]}), use_container_width=True)
    st.write(f"**Actual outcome:** {'🔴 Churned' if actual == 1 else '🟢 Stayed'}")

    st.write("**Model predictions**")
    comparison_rows = []
    for name, pipeline in bundle["fitted"].items():
        proba = pipeline.predict_proba(row)[0, 1]
        predicted = int(pipeline.predict(row)[0])
        comparison_rows.append({
            "Model": name,
            "Predicted": "Churned" if predicted == 1 else "Stayed",
            "Churn probability": round(proba, 4),
            "Correct": "✅" if predicted == actual else "❌",
        })
    st.dataframe(pd.DataFrame(comparison_rows).set_index("Model"), use_container_width=True)


def render_predict_tab(clean_df: pd.DataFrame, fitted_models: dict):
    st.subheader("Enter a customer profile and compare churn risk across all 3 models")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            credit_score = st.slider("Credit score", 300, 900, median_int(clean_df["credit_score"]))
            age = st.slider("Age", 18, 100, median_int(clean_df["age"]))
            tenure = st.slider("Tenure (years)", 0, 10, median_int(clean_df["tenure"]))
        with col2:
            balance = st.number_input("Balance", 0.0, 300000.0, median_float(clean_df["balance"]), step=1000.0)
            estimated_salary = st.number_input(
                "Estimated salary", 0.0, 250000.0, median_float(clean_df["estimated_salary"]), step=1000.0
            )
            products_number = st.selectbox("Number of products", [1, 2, 3, 4], index=0)
        with col3:
            country = st.selectbox("Country", sorted(clean_df["country"].dropna().unique()))
            gender = st.selectbox("Gender", sorted(clean_df["gender"].dropna().unique()))
            credit_card = st.selectbox("Has credit card?", ["Yes", "No"])
            active_member = st.selectbox("Active member?", ["Yes", "No"])

        submitted = st.form_submit_button("Predict churn risk")

    if submitted:
        input_row = build_input_row(
            credit_score=credit_score,
            country=country,
            gender=gender,
            age=age,
            tenure=tenure,
            balance=balance,
            products_number=products_number,
            credit_card=1 if credit_card == "Yes" else 0,
            active_member=1 if active_member == "Yes" else 0,
            estimated_salary=estimated_salary,
        )
        render_predictions(fitted_models, input_row)


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
def main():
    load_css()
    render_hero()

    raw_df = get_raw_data()
    clean_df = get_clean_data()
    bundle = train_all_models()
    results_df = bundle["results_df"]
    best_model_name = results_df["ROC_AUC"].idxmax()

    with st.sidebar:
        st.header("Dataset")
        st.metric("Rows", f"{clean_df.shape[0]:,}")
        st.metric("Churn rate", f"{clean_df[TARGET].mean():.1%}")
        st.divider()
        st.header("Best model")
        st.markdown(
            f"""
            <div class="best-model-badge">
                <div class="badge-title">🏆 {best_model_name}</div>
                <div class="badge-sub">ROC-AUC: {results_df.loc[best_model_name, 'ROC_AUC']:.3f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption(
            "SMOTE is applied only inside the training fold of each pipeline — "
            "the 20% test set is never resampled, so evaluation stays leak-free."
        )

    tab_overview, tab_compare, tab_test, tab_predict = st.tabs(
        ["📊 Data Overview", "🤖 Model Comparison", "🧪 Test on Sample", "🔮 Live Prediction"]
    )

    with tab_overview:
        render_overview_tab(raw_df, clean_df)
    with tab_compare:
        render_comparison_tab(bundle)
    with tab_test:
        render_test_sample_tab(bundle)
    with tab_predict:
        render_predict_tab(clean_df, bundle["fitted"])


if __name__ == "__main__":
    main()
