# W2D1 – Feature Engineering & Encoding

## Overview
This project focuses on Exploratory Data Analysis (EDA) and Feature Engineering using the Titanic dataset. The objective is to understand the dataset, identify patterns, handle categorical variables, scale numerical features, and select important features for Machine Learning.

## Dataset
**Titanic Dataset – Kaggle**

The dataset contains passenger information such as:
- PassengerId
- Survived
- Pclass
- Name
- Sex
- Age
- SibSp
- Parch
- Ticket
- Fare
- Cabin
- Embarked

**Target Variable:** `Survived`
- `0` – Did not survive
- `1` – Survived

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Tasks Performed

### 1. Exploratory Data Analysis (EDA)
- Dataset overview using `head()`, `info()` and `describe()`.
- Identified missing values and calculated missing percentages.
- Analysed target variable distribution.
- Created visualizations to understand numerical distributions.
- Performed correlation analysis using a heatmap.
- Detected potential outliers using the IQR method and boxplots.

### 2. Categorical Encoding
- LabelEncoder
- OneHotEncoder
- OrdinalEncoder

### 3. Feature Scaling
- StandardScaler
- MinMaxScaler
- RobustScaler

### 4. Feature Selection
- Applied SelectKBest.
- Identified the top 5 relevant features.
- Analysed feature importance and relevance.

## Project Structure

```text
W2D1_Feature_Engineering/
│
├── data/
│   └── Titanic dataset files
│
├── notebooks/
│   └── week2_day1_eda.ipynb
│
├── Encoding.py
│
├── README.md
│
└── docs/
    └── EDA visualizations
```

*Adjust the structure to match the files actually present in your repository.*

## Learning Outcomes
- Understood the importance of Feature Engineering.
- Learned how to encode categorical variables.
- Understood numerical feature scaling techniques.
- Learned to identify and analyse outliers.
- Performed correlation analysis.
- Applied feature selection using SelectKBest.
- Practised working with Scikit-learn and Pandas.

## Conclusion
This practical demonstrates how raw data can be explored and transformed into a suitable format for Machine Learning. EDA, encoding, scaling and feature selection are important steps in building reliable ML models.

---

**Week 2 – Day 1 | AI/ML Learning Path**
