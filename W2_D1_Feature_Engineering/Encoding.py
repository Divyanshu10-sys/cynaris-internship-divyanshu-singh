#Label Encoder
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder 
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

data = ['Male' , 'Female' , 'Female' , 'Male']
encoder = LabelEncoder()
encoded = encoder.fit_transform(data)

print(encoded)

#One Hot Encoder 
data = {
    'Department' : ['CSE' ,'IT' ,'CSE(CS)' ,'Mechanical']
}

data = pd.DataFrame(data)

encoder = OneHotEncoder(sparse_output=False)
encoding = encoder.fit_transform(data[['Department']])

print(encoding)

#Ordinal Encoder

data = [['Low'] , ['Medium'] , ['High']]

encoder = OrdinalEncoder(categories = [['Low' , 'Medium' , 'High']])

encoded = encoder.fit_transform(data)

print(encoded) 


data = pd.read_csv('W2D1_Feature_Engineering/data/train.csv')

print(data.head())
print('Row and columns:' , data.shape)
print(data.info())
print(data.describe())

print('Missing values:')
print(data.isnull().sum())

missing_values = data.isnull().sum()/len(data)*100

print(missing_values)

missing_col = missing_values[missing_values>5]
print(missing_col)


print("Surival count:")
print(data["Survived"].value_counts())

print("Survival percentage")
print(data["Survived"].value_counts(normalize = True)*100)

data['Survived'].value_counts().plot(kind = 'bar' , figsize=(6 ,4))

plt.title("Survied Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("No of percentage")

plt.xticks(rotation = 0)
plt.show()

#select numerical columns
numeric_data = data.select_dtypes(include='number')

correlation = numeric_data.corr()
print(correlation)


plt.figure(figsize=(10,6))
sns.heatmap(correlation,annot = True , cmap='coolwarm',fmt = '.2f')
plt.title('train dataset correlation Heatmap')
plt.show()

upper = correlation.where(
    np.triu(np.ones(correlation.shape),k=1).astype(bool)
)

top_3 = upper.abs().stack().sort_values(ascending=False).head(3)

print(top_3)

plt.figure(figsize=(7 , 5))
plt.hist(data['Age'].dropna(),bins = 20)


plt.title('Age Distribution of Titanic Passengers')

plt.xlabel('Age')
plt.ylabel('Number of passenger')

plt.show()

Q1 = data['Fare'].quantile(0.25)
Q3 = data['Fare'].quantile(0.75)

IQR = Q3-Q1

Lower_limit = Q1 - 1.5*IQR
upper_limit = Q3 + 1.5*IQR

outlier = data[
    (data['Fare'] < Lower_limit) |
    (data['Fare'] > upper_limit)
] 

print("Lower Limit:" , Lower_limit)
print("upper Limit:" , upper_limit)
print(len(outlier))

plt.figure(figsize=(10,6))
plt.boxplot(data['Fare'].dropna())
plt.tittle("Titanic Fare Outlier Detection")
plt.ylabel('Fare')

plt.show()