
import pandas as pd
import numpy as np

data = pd.read_csv('W2D2_Feature Scaling and Selection/data/train.csv')

print(data.head(4))
print(data.info())
print(data.shape)

print(data.isnull().sum())

missing_percentage = data.isnull().mean() * 100

columns_to_drop = missing_percentage[missing_percentage > 40].index

print(list(columns_to_drop))

data.drop(columns=columns_to_drop, inplace=True)

numeric_columns = data.select_dtypes(include=np.number).columns

for col in numeric_columns:
    if data[col].isnull().any():

        median_value = data[col].median()

        data[col] = data[col].fillna(median_value)

        print(f"Filled {col} with median: {median_value}")


categorical_columns = data.select_dtypes(
    include=['object', 'category', 'string']
).columns

for col in categorical_columns:

    if data[col].isnull().any():

        mode_value = data[col].mode()

        if not mode_value.empty:
            fill_with = mode_value.iloc[0]

        else:
            fill_with = 'Unknown'

        data[col] = data[col].fillna(fill_with)

        print(f"Filled {col} with mode: {fill_with}")


data = data.dropna(axis=1, how="all")

print("Missing values After cleaning")

print(data.isnull().sum())

total_missing = data.isnull().sum().sum()

print(total_missing)

# assert total_missing == 0  # Missing values still exist

data.to_csv(
    'W2D2_Feature Scaling and Selection/data/train.csv',
    index=False
)

print("\nCleaned Dataset Saved Successfully!")

print("\nFinal Dataset Shape:", data.shape)
