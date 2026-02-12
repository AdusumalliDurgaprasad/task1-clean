import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
data = pd.read_csv('Titanic-Dataset.csv')

print(data.head())
print(data.info())
print(data.isnull().sum())
# Age → median
data['Age'].fillna(data['Age'].median(), inplace=True)

# Embarked → mode
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Cabin → drop (too many nulls)
data.drop(columns=['Cabin'], inplace=True)

print(data.isnull().sum())
le = LabelEncoder()

data['Sex'] = le.fit_transform(data['Sex'])
data['Embarked'] = le.fit_transform(data['Embarked'])
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
sns.boxplot(x=data['Age'])
plt.title('Age Boxplot')

plt.subplot(1,2,2)
sns.boxplot(x=data['Fare'])
plt.title('Fare Boxplot')

plt.show()
Q1 = data['Fare'].quantile(0.25)
Q3 = data['Fare'].quantile(0.75)
IQR = Q3 - Q1

data = data[(data['Fare'] >= Q1 - 1.5 * IQR) & 
            (data['Fare'] <= Q3 + 1.5 * IQR)]
scaler = StandardScaler()

num_cols = ['Age', 'Fare', 'SibSp', 'Parch']

data[num_cols] = scaler.fit_transform(data[num_cols])
print(data.head())
print(data.describe())
print(data.isnull().sum())
data.to_csv('cleaned_titanic.csv', index=False)