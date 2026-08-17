#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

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


# In[2]:


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DATA_PATH = "data/hcvdat0.csv"
MODEL_DIR = "model"
TEST_DATA_PATH = "test_data.csv"

RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)


# In[3]:


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())


# In[4]:


# ---------------------------------------------------------
# Clean column names
# ---------------------------------------------------------

df.columns = [str(col).strip() for col in df.columns]

# The UCI dataset contains an ID column.
# It is an identifier and should not be used as a feature.

if "ID" in df.columns:
    df = df.drop(columns=["ID"])


# In[5]:


# ---------------------------------------------------------
# Target
# ---------------------------------------------------------

TARGET = "Category"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )

# Convert category values to strings before encoding.
# This handles values such as 0, 0s, 1, 2 and 3 consistently.

df[TARGET] = df[TARGET].astype(str).str.strip()

print("\nTarget distribution:")
print(df[TARGET].value_counts())


# In[6]:


# ---------------------------------------------------------
# Encode target
# ---------------------------------------------------------

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(df[TARGET])

X = df.drop(columns=[TARGET])

print("\nTarget classes:")
for index, label in enumerate(label_encoder.classes_):
    print(index, "=", label)


# In[7]:


# ---------------------------------------------------------
# Identify feature types
# ---------------------------------------------------------

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=[np.number]
).columns.tolist()

print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# In[8]:


# ---------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)


# In[9]:


# ---------------------------------------------------------
# Train/test split
# ---------------------------------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# In[10]:


# ---------------------------------------------------------
# Save test data
# ---------------------------------------------------------

test_data = X_test.copy()

# Store original target labels rather than encoded numbers.
test_data[TARGET] = label_encoder.inverse_transform(y_test)

test_data.to_csv(TEST_DATA_PATH, index=False)

print("\nTest data saved to:", TEST_DATA_PATH)


# In[11]:


# ---------------------------------------------------------
# Define models
# ---------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=6
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Naive Bayes": GaussianNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        max_depth=10
    ),

    "SVM": SVC(
        probability=True,
        random_state=RANDOM_STATE
    )
}


# In[12]:


# ---------------------------------------------------------
# Evaluation function
# ---------------------------------------------------------

def calculate_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_probability = model.predict_proba(X_test)
    else:
        y_probability = None

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    mcc = matthews_corrcoef(y_test, y_pred)

    # Multiclass ROC-AUC
    if y_probability is not None:
        try:
            auc = roc_auc_score(
                y_test,
                y_probability,
                multi_class="ovr",
                average="macro"
            )
        except ValueError:
            auc = np.nan
    else:
        auc = np.nan

    return {
        "Accuracy": accuracy,
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MCC": mcc
    }



# In[13]:


# ---------------------------------------------------------
# Train all models
# ---------------------------------------------------------

results = []

print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)

for model_name, classifier in models.items():

    print(f"\nTraining: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)

    metrics = calculate_metrics(
        pipeline,
        X_test,
        y_test
    )

    results.append({
        "ML Model Name": model_name,
        **metrics
    })

    # Save complete preprocessing + model pipeline
    filename = model_name.lower().replace(" ", "_") + ".pkl"

    model_path = os.path.join(
        MODEL_DIR,
        filename
    )

    joblib.dump(
        pipeline,
        model_path
    )

    print("Saved:", model_path)


# In[14]:


# ---------------------------------------------------------
# Comparison table
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n")
print("=" * 90)
print("MODEL COMPARISON")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# In[15]:


# ---------------------------------------------------------
# Save metrics
# ---------------------------------------------------------

results_df.to_csv(
    os.path.join(MODEL_DIR, "model_metrics.csv"),
    index=False
)

# Save label encoder
joblib.dump(
    label_encoder,
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

# Save metadata
metadata = {
    "target": TARGET,
    "random_state": RANDOM_STATE,
    "test_size": 0.20,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "classes": label_encoder.classes_.tolist()
}

with open(
    os.path.join(MODEL_DIR, "metadata.json"),
    "w"
) as file:
    json.dump(metadata, file, indent=4)


# In[16]:


# ---------------------------------------------------------
# Detailed reports
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CLASSIFICATION REPORTS")
print("=" * 70)

for model_name in models.keys():

    filename = model_name.lower().replace(" ", "_") + ".pkl"

    model_path = os.path.join(
        MODEL_DIR,
        filename
    )

    pipeline = joblib.load(model_path)

    y_pred = pipeline.predict(X_test)

    print("\n" + "-" * 70)
    print(model_name)
    print("-" * 70)

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )
print("\nTraining completed successfully.")


# In[ ]:




