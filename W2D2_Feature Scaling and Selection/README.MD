# W2D2 – Feature Scaling & Selection

## Overview
This project focuses on handling missing data, encoding categorical variables, applying feature scaling techniques, and selecting important features using Python and Scikit-learn.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn


## Part 1 – Missing Data Handling

### Tasks Performed
1. Loaded the dataset using Pandas.
2. Identified missing values using `isnull().sum()`.
3. Calculated missing value percentages for each column.
4. Dropped columns containing more than 40% missing values.
5. Applied median imputation to numerical columns.
6. Applied mode imputation to categorical columns.
7. Verified missing values after cleaning.
8. Exported the cleaned dataset as `cleaned_dataset.csv`.

### Techniques Used
- Median Imputation
- Mode Imputation
- Missing Value Percentage Analysis

## Part 2 – Feature Scaling & Selection

### Tasks Performed

**1. Label Encoding**
- Converted categorical values into numerical labels using LabelEncoder.

**2. One-Hot Encoding**
- Converted categorical values into separate binary columns using OneHotEncoder.

**3. Ordinal Encoding**
- Converted ordered categorical values (Low, Medium, High) into numerical values using OrdinalEncoder.

**4. Feature Scaling**

Applied three scaling techniques:

- StandardScaler
- MinMaxScaler
- RobustScaler

**5. Data Visualization**
- Compared feature distributions before and after Standard Scaling.
- Generated a histogram using Matplotlib.

**6. Feature Selection**
- Applied SelectKBest with f_classif.
- Calculated feature scores and displayed the top five selected features.

## Output Files

- `cleaned_dataset.csv` – Dataset after missing value handling.
- `feature_engineering_dataset.csv` – Dataset after Standard Scaling.
- `standard_scaling_distribution.png` – Before and after scaling visualization.

## Libraries Installation

```bash
pip install pandas numpy matplotlib scikit-learn
```

## How to Run

Run Part 1 first:

```bash
python Part1_Missing_Data.py
```

Then run Part 2:

```bash
python Part2_Feature_Scaling_Selection.py
```

## Learning Outcomes

- Understood different missing data handling techniques.
- Learned categorical encoding methods.
- Implemented multiple feature scaling techniques.
- Visualized the effects of feature scaling.
- Learned feature selection using SelectKBest.
- Practiced data preprocessing using Pandas and Scikit-learn.

## Conclusion

Successfully implemented missing data handling, categorical encoding, feature scaling, visualization, and feature selection techniques as part of Cynaris Solutions Week 2 Day 2 training.
