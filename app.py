#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="HCV Classification Lab",
    page_icon="🧪",
    layout="wide"
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")


# =========================================================
# DATASET SETTINGS
# =========================================================

TARGET = "Category"


# HCV dataset input features
DEFAULT_FEATURES = [
    "Age",
    "Sex",
    "ALB",
    "ALP",
    "ALT",
    "AST",
    "BIL",
    "CHE",
    "CHOL",
    "CREA",
    "GGT",
    "PROT"
]


# =========================================================
# MODEL FILE MAPPING
# =========================================================

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl"
}


# =========================================================
# LOAD LABEL ENCODER
# =========================================================

LABEL_ENCODER_PATH = os.path.join(
    MODEL_DIR,
    "label_encoder.pkl"
)


# =========================================================
# LOAD METADATA IF AVAILABLE
# =========================================================

METADATA_PATH = os.path.join(
    MODEL_DIR,
    "metadata.json"
)

metadata = {}

if os.path.exists(METADATA_PATH):
    try:
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)
    except Exception:
        metadata = {}


# Try to obtain feature names from metadata
FEATURES = DEFAULT_FEATURES

if isinstance(metadata, dict):

    possible_feature_keys = [
        "features",
        "feature_names",
        "input_features",
        "columns"
    ]

    for key in possible_feature_keys:
        if key in metadata and isinstance(metadata[key], list):
            FEATURES = metadata[key]
            break


# =========================================================
# LOAD LABEL ENCODER
# =========================================================

label_encoder = None

if os.path.exists(LABEL_ENCODER_PATH):
    try:
        label_encoder = joblib.load(
            LABEL_ENCODER_PATH
        )
    except Exception:
        label_encoder = None


# =========================================================
# HELPER FUNCTION: DISPLAY CLASS LABEL
# =========================================================

def decode_labels(values):
    """
    Convert encoded target values back to their original
    class labels when a label encoder is available.
    """

    values = np.asarray(values)

    if label_encoder is not None:

        try:
            return label_encoder.inverse_transform(
                values.astype(int)
            )

        except Exception:
            pass

    return values


# =========================================================
# HELPER FUNCTION: LOAD MODEL
# =========================================================

@st.cache_resource
def load_model(model_name):

    if model_name not in MODEL_FILES:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model_path = os.path.join(
        MODEL_DIR,
        MODEL_FILES[model_name]
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


# =========================================================
# HELPER FUNCTION: SAFE AUC
# =========================================================

def calculate_auc(model, X_test, y_test, predictions):

    try:

        # -------------------------------------------------
        # Binary / multiclass probabilities
        # -------------------------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                X_test
            )

            unique_classes = np.unique(y_test)

            if len(unique_classes) == 2:

                if probabilities.ndim == 2:
                    return roc_auc_score(
                        y_test,
                        probabilities[:, 1]
                    )

            else:

                return roc_auc_score(
                    y_test,
                    probabilities,
                    multi_class="ovr",
                    average="weighted"
                )

        # -------------------------------------------------
        # Decision function
        # -------------------------------------------------

        elif hasattr(model, "decision_function"):

            decision_values = model.decision_function(
                X_test
            )

            unique_classes = np.unique(y_test)

            if len(unique_classes) == 2:

                return roc_auc_score(
                    y_test,
                    decision_values
                )

            else:

                return roc_auc_score(
                    y_test,
                    decision_values,
                    multi_class="ovr",
                    average="weighted"
                )

        # -------------------------------------------------
        # Fallback
        # -------------------------------------------------

        return roc_auc_score(
            y_test,
            predictions,
            multi_class="ovr",
            average="weighted"
        )

    except Exception:
        return np.nan


# =========================================================
# HELPER FUNCTION: EVALUATE MODEL
# =========================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    auc = calculate_auc(
        model,
        X_test,
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    return {
        "Accuracy": accuracy,
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MCC": mcc,
        "Predictions": predictions
    }


# =========================================================
# HEADER
# =========================================================

st.title("🧪 HCV Classification Lab")

st.markdown(
    """
    ### Interactive comparison of machine learning classifiers

    This application demonstrates the performance of six
    classification models using the UCI HCV dataset.
    """
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("Experiment Controls")


uploaded_file = st.sidebar.file_uploader(
    "Upload test CSV",
    type=["csv"],
    help="Upload the test_data.csv generated by the training script."
)


model_choice = st.sidebar.selectbox(
    "Select classification model",
    ["All Models"] + list(MODEL_FILES.keys())
)


st.sidebar.markdown("---")

st.sidebar.info(
    """
    Upload the test_data.csv generated by the
    training script to reproduce the evaluation results.
    """
)


# =========================================================
# INITIAL INFORMATION
# =========================================================

if uploaded_file is None:

    st.info(
        "Please upload the test CSV file from the sidebar."
    )

    st.subheader("Expected test file")

    st.write(
        f"""
        The uploaded CSV should contain the
        **{len(FEATURES)} input features** and the
        **{TARGET}** target column.
        """
    )

    st.subheader("Available models")

    for model_name in MODEL_FILES:
        st.write(f"• {model_name}")

    st.stop()


# =========================================================
# READ UPLOADED CSV
# =========================================================

try:

    data = pd.read_csv(
        uploaded_file
    )

except Exception as e:

    st.error(
        f"Could not read the CSV file: {e}"
    )

    st.stop()


# =========================================================
# VALIDATE TARGET
# =========================================================

if TARGET not in data.columns:

    st.error(
        f"The uploaded CSV must contain the '{TARGET}' column."
    )

    st.write(
        "Columns found in the uploaded file:"
    )

    st.write(
        list(data.columns)
    )

    st.stop()


# =========================================================
# VALIDATE FEATURES
# =========================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in data.columns
]


if missing_features:

    st.error(
        "The uploaded CSV is missing the following "
        f"required features: {missing_features}"
    )

    st.stop()


# =========================================================
# DISPLAY DATASET INFORMATION
# =========================================================

st.success(
    f"Test dataset loaded successfully: "
    f"{data.shape[0]} rows × {data.shape[1]} columns"
)


with st.expander("View uploaded test data"):

    st.dataframe(
        data,
        use_container_width=True
    )


# =========================================================
# PREPARE X AND Y
# =========================================================

X_test = data[FEATURES].copy()

y_original = data[TARGET].copy()


# ---------------------------------------------------------
# Convert categorical/numeric values
# ---------------------------------------------------------

# Sex may sometimes be represented as strings.
# Convert it into numeric values if necessary.

if "Sex" in X_test.columns:

    if not pd.api.types.is_numeric_dtype(
        X_test["Sex"]
    ):

        sex_mapping = {
            "m": 1,
            "male": 1,
            "f": 0,
            "female": 0
        }

        X_test["Sex"] = (
            X_test["Sex"]
            .astype(str)
            .str.lower()
            .map(sex_mapping)
        )


# ---------------------------------------------------------
# Convert all features to numeric
# ---------------------------------------------------------

for column in X_test.columns:

    X_test[column] = pd.to_numeric(
        X_test[column],
        errors="coerce"
    )


# ---------------------------------------------------------
# Handle missing feature values
# ---------------------------------------------------------

if X_test.isnull().any().any():

    missing_count = X_test.isnull().sum().sum()

    st.warning(
        f"{missing_count} missing feature values were "
        "detected. Median imputation was applied."
    )

    X_test = X_test.fillna(
        X_test.median(numeric_only=True)
    )


# =========================================================
# PREPARE TARGET
# =========================================================

if label_encoder is not None:

    try:

        # If target is already numeric and compatible
        if pd.api.types.is_numeric_dtype(
            y_original
        ):

            y_test = y_original.astype(int).values

        else:

            y_test = label_encoder.transform(
                y_original
            )

    except Exception:

        st.error(
            "The target values in test_data.csv do not "
            "match the classes used during model training."
        )

        st.write(
            "Target values found:"
        )

        st.write(
            y_original.unique()
        )

        st.stop()

else:

    # Fallback if no label encoder exists
    try:
        y_test = pd.to_numeric(
            y_original
        ).astype(int).values

    except Exception:

        st.error(
            "label_encoder.pkl was not found and the "
            "Category column could not be converted to integers."
        )

        st.stop()


# =========================================================
# ALL MODELS
# =========================================================

if model_choice == "All Models":

    st.header("Model Comparison")

    all_results = []

    progress_bar = st.progress(0)

    total_models = len(MODEL_FILES)

    for index, model_name in enumerate(
        MODEL_FILES.keys()
    ):

        try:

            model = load_model(
                model_name
            )

            result = evaluate_model(
                model,
                X_test,
                y_test
            )

            all_results.append(
                {
                    "ML Model": model_name,
                    "Accuracy": result["Accuracy"],
                    "AUC": result["AUC"],
                    "Precision": result["Precision"],
                    "Recall": result["Recall"],
                    "F1": result["F1"],
                    "MCC": result["MCC"]
                }
            )

        except Exception as e:

            st.error(
                f"Error evaluating {model_name}: {e}"
            )

        progress_bar.progress(
            (index + 1) / total_models
        )

    progress_bar.empty()


    # -----------------------------------------------------
    # Results table
    # -----------------------------------------------------

    if len(all_results) == 0:

        st.error(
            "None of the models could be evaluated."
        )

        st.stop()


    results_df = pd.DataFrame(
        all_results
    )


    st.subheader("Evaluation Metrics")

    st.dataframe(
        results_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "AUC": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "MCC": "{:.4f}"
            }
        ),
        use_container_width=True
    )


    # -----------------------------------------------------
    # Best model
    # -----------------------------------------------------

    best_index = results_df[
        "F1"
    ].idxmax()

    best_model_name = results_df.loc[
        best_index,
        "ML Model"
    ]

    st.success(
        f"Overall best model based on weighted F1 Score: "
        f"**{best_model_name}**"
    )


    # -----------------------------------------------------
    # Comparison chart
    # -----------------------------------------------------

    st.subheader(
        "Model Performance Comparison"
    )

    chart_df = results_df.set_index(
        "ML Model"
    )[
        [
            "Accuracy",
            "AUC",
            "Precision",
            "Recall",
            "F1",
            "MCC"
        ]
    ]

    st.bar_chart(
        chart_df
    )


    # -----------------------------------------------------
    # Detailed view of best model
    # -----------------------------------------------------

    st.subheader(
        f"Confusion Matrix — {best_model_name}"
    )

    try:

        best_model = load_model(
            best_model_name
        )

        best_result = evaluate_model(
            best_model,
            X_test,
            y_test
        )

        cm = confusion_matrix(
            y_test,
            best_result["Predictions"]
        )

        class_names = decode_labels(
            np.unique(y_test)
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )

        ax.set_xlabel(
            "Predicted Class"
        )

        ax.set_ylabel(
            "Actual Class"
        )

        ax.set_title(
            f"Confusion Matrix — {best_model_name}"
        )

        st.pyplot(fig)

        plt.close(fig)

    except Exception as e:

        st.warning(
            f"Could not display the confusion matrix: {e}"
        )


# =========================================================
# INDIVIDUAL MODEL
# =========================================================

else:

    st.header(
        model_choice
    )

    # -----------------------------------------------------
    # Load selected model
    # -----------------------------------------------------

    try:

        model = load_model(
            model_choice
        )

    except Exception as e:

        st.error(
            f"Unable to load {model_choice}: {e}"
        )

        st.stop()


    # -----------------------------------------------------
    # Evaluate selected model
    # -----------------------------------------------------

    try:

        results = evaluate_model(
            model,
            X_test,
            y_test
        )

    except Exception as e:

        st.error(
            f"Unable to evaluate {model_choice}: {e}"
        )

        st.stop()


    # -----------------------------------------------------
    # Evaluation Metrics
    # -----------------------------------------------------

    st.subheader(
        "Evaluation Metrics"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Accuracy",
            f"{results['Accuracy']:.4f}"
        )


    with col2:

        if pd.isna(results["AUC"]):

            auc_display = "N/A"

        else:

            auc_display = (
                f"{results['AUC']:.4f}"
            )

        st.metric(
            "AUC",
            auc_display
        )


    with col3:

        st.metric(
            "Precision",
            f"{results['Precision']:.4f}"
        )


    col4, col5, col6 = st.columns(3)


    with col4:

        st.metric(
            "Recall",
            f"{results['Recall']:.4f}"
        )


    with col5:

        st.metric(
            "F1 Score",
            f"{results['F1']:.4f}"
        )


    with col6:

        st.metric(
            "MCC",
            f"{results['MCC']:.4f}"
        )


    # -----------------------------------------------------
    # Confusion Matrix
    # -----------------------------------------------------

    st.subheader(
        "Confusion Matrix"
    )


    cm = confusion_matrix(
        y_test,
        results["Predictions"]
    )


    class_names = decode_labels(
        np.unique(y_test)
    )


    fig, ax = plt.subplots(
        figsize=(7, 5)
    )


    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )


    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "Actual Class"
    )

    ax.set_title(
        f"Confusion Matrix — {model_choice}"
    )


    st.pyplot(fig)

    plt.close(fig)


    # -----------------------------------------------------
    # Classification Report
    # -----------------------------------------------------

    st.subheader(
        "Classification Report"
    )


    try:

        report = classification_report(
            y_test,
            results["Predictions"],
            target_names=[
                str(x)
                for x in class_names
            ],
            output_dict=True,
            zero_division=0
        )


        report_df = pd.DataFrame(
            report
        ).transpose()


        st.dataframe(
            report_df.round(4),
            use_container_width=True
        )

    except Exception as e:

        st.warning(
            f"Could not generate classification report: {e}"
        )


    # -----------------------------------------------------
    # Sample Predictions
    # -----------------------------------------------------

    st.subheader(
        "Sample Predictions"
    )


    prediction_data = X_test.copy()


    prediction_data["Actual"] = (
        decode_labels(y_test)
    )


    prediction_data["Predicted"] = (
        decode_labels(
            results["Predictions"]
        )
    )


    st.dataframe(
        prediction_data.head(10),
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "HCV Classification Lab | Machine Learning Classification Assignment"
)

