# W1D4 – Exploratory Data Analysis (EDA)

## 📌 Project Overview
This project focuses on Exploratory Data Analysis (EDA) using Python, Pandas, Matplotlib, and Seaborn. The objective is to load, explore, analyze, and visualize the Titanic dataset to understand its structure, identify missing values, and discover patterns before applying Machine Learning algorithms.

## 🎯 Learning Objectives
- Understand and explore real-world datasets using Pandas.
- Identify missing values and examine data types.
- Generate statistical summaries.
- Visualize numerical data distributions.
- Analyze relationships between numerical features using correlation.
- Identify frequent categories using count plots.
- Document observations and data quality issues.

## 🛠️ Technologies Used
- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Titanic Dataset** – Kaggle dataset

## 📂 Project Structure
```text
W1D4_EDA/
│
├── data/
│   ├── titanic.zip
│   └── train.csv
│
├── eda_analysis.py
└── README.md
```

## ⚙️ Tasks Completed

### 1. Dataset Loading
- Loaded the Titanic dataset using `pd.read_csv()`.
- Displayed dataset shape, column names, and first five rows.

### 2. Data Exploration
Used the following Pandas functions:
- `df.describe()` – Statistical summary.
- `df.info()` – Dataset structure and data types.
- `df.isnull().sum()` – Missing value analysis.

### 3. Data Visualization
Created the following visualizations:
- **Distribution Plots:** Examined numerical feature distributions using Seaborn histograms.
- **Correlation Heatmap:** Identified relationships between numerical columns.
- **Top-10 Category Counts:** Visualized the most frequent categories using bar plots.

### 4. EDA Narrative
Documented observations about the dataset, suspicious values, missing data, and potential improvements required before Machine Learning.

## 🔍 Key Observations
- The Titanic dataset contains passenger-related information.
- The Age column contains missing values.
- The Cabin column has a significant number of missing values.
- The Embarked column contains a few missing entries.
- Numerical and categorical visualizations help identify patterns and potential data quality issues.

## ▶️ How to Run the Project

1. Clone the repository or download the project.
2. Install the required libraries:

```bash
pip install pandas matplotlib seaborn
```

3. Ensure `train.csv` is inside the `data` folder.
4. Run the Python script:

```bash
python eda_analysis.py
```

## 📚 Learning Outcome
Through this practical, I learned how to perform Exploratory Data Analysis using Pandas and visualization libraries. I understood how to inspect datasets, identify missing values, calculate statistical summaries, visualize distributions, analyze correlations, and document findings before building Machine Learning models.

## 👨‍💻 Author
**Divyanshu Singh**

AI/ML Learning Track – W1D4

**Commit Message:**
`feat: eda — distributions, correlations, narrative`
