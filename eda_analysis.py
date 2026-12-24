
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns   

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(BASE_DIR, "data", "train.csv")

df = pd.read_csv(data_path)

# Display dataset information
print("Dataset Shape:", df.shape)

print(df.columns)
print(df.head(5))

print(df.describe()) #Gives Statistical info 
print(df.info())
print(df.isnull().sum())

print("\n EDA observations:")

print("1.Dataset contains 891 rows and 12 columns.")
print("2. Age column contains missing values.")
print("3. Cabin column contains a large number of missing values.")
print("4. Embarked column contains a few missing values.")
print("5. Survived column represents passenger survival status (0 or 1).")


numeric_columns = df.select_dtypes(include = 'number').columns

for columns in numeric_columns:
    plt.figure(figsize=(8,5))
    sns.histplot(data = df, x = columns , kde = True)
    plt.title(f'Distribution of {columns}')
    plt.xlabel(columns)
    plt.ylabel('Frequency')
    plt.show()

    correlation = df.select_dtypes(include = 'number').corr()

    plt.figure(figsize= (10, 8))
    sns.heatmap(correlation, annot = True, cmap = 'coolwarm' , fmt = '.2f')
    plt.title('Correlation Heatmap')
    plt.show()

    categorical_col = df.select_dtypes(include = 'object').columns

    for col in categorical_col:
        plt.figure(figsize=(10,5))
       
    top_10 = df[col].value_counts().head(10)

    sns.barplot(x = top_10.index, y = top_10.values)

    plt.title(f'Top 10 Categories in {col}')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.xticks(rotation = 45)

    plt.show()
    


