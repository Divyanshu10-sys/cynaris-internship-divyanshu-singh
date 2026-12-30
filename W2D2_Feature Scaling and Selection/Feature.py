
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.feature_selection import SelectKBest, f_classif

df = pd.read_csv("data/cleaned_dataset.csv")


print("\nDataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Columns:", numeric_columns)
print("Categorical Columns:", categorical_columns)

if categorical_columns:

    label_encoder = LabelEncoder()

    column = categorical_columns[0]

    df[column + "_LabelEncoded"] = label_encoder.fit_transform(
        df[column].astype(str)
    )

    print("\nLabel Encoding:", column)

    print(df[[column, column + "_LabelEncoded"]].head())

if categorical_columns:

    column = categorical_columns[0]

    one_hot_encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoded_data = one_hot_encoder.fit_transform(
        df[[column]].astype(str)
    )

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=one_hot_encoder.get_feature_names_out([column]),
        index=df.index
    )

    print("\nOne Hot Encoded Data:")

    print(encoded_df.head())

ordinal_categories = [
    ["Low", "Medium", "High"]
]

ordinal_encoder = OrdinalEncoder(
    categories=ordinal_categories,
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

ordinal_example = pd.DataFrame({
    "Performance": ["Low", "Medium", "High", "Low", "High"]
})

ordinal_example["Encoded"] = ordinal_encoder.fit_transform(
    ordinal_example[["Performance"]]
)

print("\nOrdinal Encoding Example:")

print(ordinal_example)

if len(numeric_columns) >= 1:

    numerical_data = df[numeric_columns].copy()

    standard_scaler = StandardScaler()

    standard_scaled = standard_scaler.fit_transform(
        numerical_data
    )

    standard_df = pd.DataFrame(
        standard_scaled,
        columns=numeric_columns,
        index=df.index
    )

    print("\nStandard Scaler:")
    print(standard_df.head())

    minmax_scaler = MinMaxScaler()

    minmax_scaled = minmax_scaler.fit_transform(
        numerical_data
    )

    minmax_df = pd.DataFrame(
        minmax_scaled,
        columns=numeric_columns,
        index=df.index
    )

    print("\nMinMax Scaler:")
    print(minmax_df.head())

    robust_scaler = RobustScaler()

    robust_scaled = robust_scaler.fit_transform(
        numerical_data
    )

    robust_df = pd.DataFrame(
        robust_scaled,
        columns=numeric_columns,
        index=df.index
    )

    print("\nRobust Scaler:")
    print(robust_df.head())

    column = numeric_columns[0]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.hist(
        numerical_data[column],
        bins=20,
        edgecolor="black"
    )

    plt.title("Before Scaling")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.subplot(1, 2, 2)

    plt.hist(
        standard_df[column],
        bins=20,
        edgecolor="black"
    )

    plt.title("After Standard Scaling")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig("data/standard_scaling_distribution.png")

    plt.show()

    standard_df.to_csv(
        "data/feature_engineering_dataset.csv",
        index=False
    )

if len(numeric_columns) >= 2:

    target_column = numeric_columns[-1]

    feature_columns = [
        col for col in numeric_columns
        if col != target_column
    ]

    X = df[feature_columns]
    y = df[target_column]

    selector = SelectKBest(
        score_func=f_classif,
        k=min(5, len(feature_columns))
    )

    selector.fit(X, y)

    scores = pd.DataFrame({
        "Feature": feature_columns,
        "Score": selector.scores_
    })

    scores = scores.sort_values(
        by="Score",
        ascending=False
    )

    print("\nTop Features:")

    print(scores.head(5))

else:

    print("\nNot enough numerical columns for SelectKBest.")
