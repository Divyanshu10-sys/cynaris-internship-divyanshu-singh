
# ============================================================
# W2D3: FEATURE ENGINEERING & SMOTE
# Cynaris AI/ML Internship
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE, SMOTENC

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/train.csv"
OUTPUT_DIR = "outputs"

# Change this if your dataset uses a different target name.
TARGET_COLUMN = "isFraud"

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 60)
print("1. LOADING DATASET")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ============================================================
# 3. CHECK TARGET COLUMN
# ============================================================

print("\n" + "=" * 60)
print("2. TARGET COLUMN ANALYSIS")
print("=" * 60)

if TARGET_COLUMN not in df.columns:
    possible_targets = [
        "isFraud", "Class", "target", "Target",
        "label", "Label", "fraud", "Fraud"
    ]

    detected = next(
        (col for col in possible_targets if col in df.columns),
        None
    )

    if detected is None:
        raise ValueError(
            "Target column not found. Set TARGET_COLUMN "
            "to the correct column name in the configuration."
        )

    TARGET_COLUMN = detected

print("Target column:", TARGET_COLUMN)

print("\nTarget distribution:")
print(df[TARGET_COLUMN].value_counts())

print("\nTarget percentages:")
print(df[TARGET_COLUMN].value_counts(normalize=True) * 100)

# ============================================================
# 4. REMOVE DUPLICATES
# ============================================================

print("\n" + "=" * 60)
print("3. DATA CLEANING")
print("=" * 60)

before = len(df)

df = df.drop_duplicates().copy()

print("Duplicates removed:", before - len(df))
print("New dataset shape:", df.shape)

# Remove rows with missing target values.
df = df.dropna(subset=[TARGET_COLUMN]).copy()

# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 60)
print("4. FEATURE ENGINEERING")
print("=" * 60)

original_columns = df.columns.tolist()

# ------------------------------------------------------------
# Feature 1: Amount to original balance ratio
# ------------------------------------------------------------

if {"amount", "oldbalanceOrg"}.issubset(df.columns):

    df["amount_balance_ratio"] = (
        df["amount"] /
        (df["oldbalanceOrg"].abs() + 1)
    )

    print("Created: amount_balance_ratio")

# ------------------------------------------------------------
# Feature 2: Difference in origin balance
# ------------------------------------------------------------

if {"oldbalanceOrg", "newbalanceOrig"}.issubset(df.columns):

    df["origin_balance_difference"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    print("Created: origin_balance_difference")

# ------------------------------------------------------------
# Feature 3: Difference in destination balance
# ------------------------------------------------------------

if {"newbalanceDest", "oldbalanceDest"}.issubset(df.columns):

    df["destination_balance_difference"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    print("Created: destination_balance_difference")

# ------------------------------------------------------------
# Feature 4: Log transformation of skewed numeric columns
# ------------------------------------------------------------

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

numeric_columns = [
    col for col in numeric_columns
    if col != TARGET_COLUMN
]

for col in numeric_columns:

    if (df[col].dropna() >= 0).all() and df[col].skew() > 1:

        df[f"{col}_log"] = np.log1p(df[col].clip(lower=0))

        print(f"Created: {col}_log")

# ------------------------------------------------------------
# Feature 5: Date and time features
# ------------------------------------------------------------

for col in df.select_dtypes(include=["object"]).columns:

    if any(word in col.lower() for word in ["date", "time", "timestamp"]):

        converted = pd.to_datetime(df[col], errors="coerce")

        if converted.notna().mean() > 0.5:

            df[f"{col}_year"] = converted.dt.year
            df[f"{col}_month"] = converted.dt.month
            df[f"{col}_day"] = converted.dt.day
            df[f"{col}_dayofweek"] = converted.dt.dayofweek

            print(f"Created date features from: {col}")

# ------------------------------------------------------------
# Feature 6: Text length features
# ------------------------------------------------------------

for col in df.select_dtypes(include=["object"]).columns:

    if col != TARGET_COLUMN:

        if df[col].nunique() <= 50:
            continue

        if col.lower() in ["nameorig", "namedest", "id"]:
            continue

        df[f"{col}_length"] = (
            df[col].fillna("").astype(str).str.len()
        )

        print(f"Created: {col}_length")

print("\nOriginal feature count:", len(original_columns))
print("New feature count:", len(df.columns))
print("Features added:", len(df.columns) - len(original_columns))

# ============================================================
# 6. SAVE ENGINEERED DATASET
# ============================================================

engineered_path = os.path.join(
    OUTPUT_DIR, "engineered_dataset.csv"
)

df.to_csv(engineered_path, index=False)

print("\nEngineered dataset saved:", engineered_path)

# ============================================================
# 7. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("5. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Target distribution visualization

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x=TARGET_COLUMN
)

plt.title("Target Class Distribution Before SMOTE")
plt.xlabel("Class")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "class_distribution_before.png")
)

plt.show()

# Correlation heatmap

numeric_df = df.select_dtypes(include=np.number)

if numeric_df.shape[1] >= 2:

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    )

    plt.show()

# ============================================================
# 8. PREPARE FEATURES AND TARGET
# ============================================================

print("\n" + "=" * 60)
print("6. PREPARING FEATURES AND TARGET")
print("=" * 60)

X = df.drop(columns=[TARGET_COLUMN]).copy()
y = df[TARGET_COLUMN].copy()

# Drop identifier-like columns because they usually have
# many unique values and do not represent useful patterns.

identifier_columns = [
    col for col in X.columns
    if col.lower() in [
        "id", "nameorig", "namedest", "customerid",
        "transactionid"
    ]
]

X = X.drop(columns=identifier_columns, errors="ignore")

# Remove constant columns.

constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=False) <= 1
]

X = X.drop(columns=constant_columns, errors="ignore")

# Convert target labels into numeric values.

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# ============================================================
# 9. TRAIN-TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("7. TRAIN TEST SPLIT")
print("=" * 60)

class_counts = pd.Series(y).value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "Each class needs at least two samples for stratified splitting."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ============================================================
# 10. HANDLE NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

print("\n" + "=" * 60)
print("8. PREPROCESSING FEATURES")
print("=" * 60)

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Remove unsupported infinities from numeric columns.

X_train[numeric_features] = X_train[numeric_features].replace(
    [np.inf, -np.inf], np.nan
)

X_test[numeric_features] = X_test[numeric_features].replace(
    [np.inf, -np.inf], np.nan
)

# Numeric missing values -> median.

if numeric_features:

    numeric_imputer = SimpleImputer(strategy="median")

    X_train[numeric_features] = numeric_imputer.fit_transform(
        X_train[numeric_features]
    )

    X_test[numeric_features] = numeric_imputer.transform(
        X_test[numeric_features]
    )

# Categorical missing values -> most frequent.

if categorical_features:

    categorical_imputer = SimpleImputer(
        strategy="most_frequent"
    )

    X_train[categorical_features] = categorical_imputer.fit_transform(
        X_train[categorical_features]
    )

    X_test[categorical_features] = categorical_imputer.transform(
        X_test[categorical_features]
    )

    # Ordinal encoding allows SMOTENC to identify
    # categorical columns using integer category codes.

    categorical_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X_train[categorical_features] = categorical_encoder.fit_transform(
        X_train[categorical_features].astype(str)
    )

    X_test[categorical_features] = categorical_encoder.transform(
        X_test[categorical_features].astype(str)
    )

# Ensure all feature columns are numeric.

X_train = X_train.astype(float)
X_test = X_test.astype(float)

print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

print("\n" + "=" * 60)
print("9. HANDLING IMBALANCED DATA WITH SMOTE")
print("=" * 60)

print("\nClass distribution BEFORE SMOTE:")
print(pd.Series(y_train).value_counts().sort_index())

if len(np.unique(y_train)) < 2:
    raise ValueError("SMOTE requires at least two classes.")

minority_count = pd.Series(y_train).value_counts().min()

if minority_count < 2:
    raise ValueError(
        "SMOTE needs at least two training samples in every class."
    )

k_neighbors = min(5, minority_count - 1)

if categorical_features:

    categorical_indices = [
        X_train.columns.get_loc(col)
        for col in categorical_features
    ]

    smote = SMOTENC(
        categorical_features=categorical_indices,
        random_state=RANDOM_STATE,
        k_neighbors=k_neighbors
    )

else:

    smote = SMOTE(
        random_state=RANDOM_STATE,
        k_neighbors=k_neighbors
    )

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nClass distribution AFTER SMOTE:")
print(pd.Series(y_train_balanced).value_counts().sort_index())

print("\nOriginal training shape:", X_train.shape)
print("Balanced training shape:", X_train_balanced.shape)

# ============================================================
# 12. VISUALIZE SMOTE RESULTS
# ============================================================

before_counts = pd.Series(y_train).value_counts().sort_index()
after_counts = pd.Series(y_train_balanced).value_counts().sort_index()

comparison = pd.DataFrame({
    "Before SMOTE": before_counts,
    "After SMOTE": after_counts
}).fillna(0)

comparison.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Class Distribution Before and After SMOTE")
plt.xlabel("Class")
plt.ylabel("Number of Samples")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "smote_comparison.png")
)

plt.show()

# ============================================================
# 13. SAVE BALANCED TRAINING DATASET
# ============================================================

balanced_df = pd.DataFrame(
    X_train_balanced,
    columns=X_train.columns
)

# Restore original target labels.

balanced_df[TARGET_COLUMN] = label_encoder.inverse_transform(
    np.asarray(y_train_balanced, dtype=int)
)

balanced_df.to_csv(
    os.path.join(OUTPUT_DIR, "balanced_dataset.csv"),
    index=False
)

print("\nBalanced dataset saved successfully.")

# ============================================================
# 14. TRAIN RANDOM FOREST CLASSIFIER
# ============================================================

print("\n" + "=" * 60)
print("10. MODEL TRAINING")
print("=" * 60)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    class_weight=None,
    n_jobs=-1
)

model.fit(X_train_balanced, y_train_balanced)

print("Random Forest model trained successfully.")

# ============================================================
# 15. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("11. MODEL EVALUATION")
print("=" * 60)

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print(
    "\nPrecision:",
    precision_score(y_test, y_pred, average="weighted", zero_division=0)
)

print(
    "\nRecall:",
    recall_score(y_test, y_pred, average="weighted", zero_division=0)
)

print(
    "\nF1 Score:",
    f1_score(y_test, y_pred, average="weighted", zero_division=0)
)

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=[
        str(label) for label in label_encoder.classes_
    ],
    zero_division=0
)

print(report)

# ============================================================
# 16. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)

plt.show()

# ============================================================
# 17. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Feature Importances")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "feature_importance.png")
)

plt.show()

# ============================================================
# 18. SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    model,
    os.path.join(OUTPUT_DIR, "random_forest_model.pkl")
)

print("\nModel saved successfully.")

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("W2D3 PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Original dataset:", len(df))
print("Engineered features:", len(df.columns) - len(original_columns))
print("Training records before SMOTE:", len(X_train))
print("Training records after SMOTE:", len(X_train_balanced))
print("Testing records:", len(X_test))

print("\nGenerated files:")

for file in os.listdir(OUTPUT_DIR):
    print("-", file)

print("\nAll operations completed!")
