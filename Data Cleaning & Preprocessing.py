import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

print("----------- 1. Loading and Exploring the Dataset -----------")
try:
    df = pd.read_csv("/content/archive (2).zip")
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: Make sure 'Titanic-Dataset.csv' is in the correct directory.")
    exit()

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nBasic Info:")
df.info()

print("\nNull Values Count:")
print(df.isnull().sum())
print("-" * 50)

print("\n----------- 2. Handling Missing Values -----------")
age_median = df['Age'].median()
df['Age'].fillna(age_median, inplace=True)
print(f"'Age' missing values filled with median: {age_median}")
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"'Embarked' missing values filled with mode: '{embarked_mode}'")
df.drop('Cabin', axis=1, inplace=True)
print("'Cabin' column dropped due to too many missing values.")

print("\nNull values count after handling:")
print(df.isnull().sum())
print("-" * 50)

print("\n----------- 3. Encoding Categorical Features -----------")
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
df.drop(['Name', 'Ticket'], axis=1, inplace=True)
print("DataFrame after encoding and dropping unnecessary columns:")
print(df.head())
print("-" * 50)

print("\n----------- 4. Normalizing/Standardizing Numerical Features -----------")
scaler = StandardScaler()
numerical_features = ['Age', 'Fare', 'Pclass', 'SibSp', 'Parch']
df[numerical_features] = scaler.fit_transform(df[numerical_features])

print("DataFrame after standardizing numerical features:")
print(df.head())
print("-" * 50)

print("\n----------- 5. Visualizing and Removing Outliers -----------")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.boxplot(x=df['Fare'])
plt.title('Fare Distribution (Before Outlier Removal)')
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_no_outliers = df[(df['Fare'] >= lower_bound) & (df['Fare'] <= upper_bound)]
print(f"\nOriginal DataFrame shape: {df.shape}")
print(f"DataFrame shape after removing 'Fare' outliers: {df_no_outliers.shape}")
print(f"Number of outliers removed: {df.shape[0] - df_no_outliers.shape[0]}")

plt.subplot(1, 2, 2)
sns.boxplot(x=df_no_outliers['Fare'])
plt.title('Fare Distribution (After Outlier Removal)')

plt.tight_layout()
plt.show()
