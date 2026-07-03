import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor


df = pd.read_csv("data_1000.csv")

print("Initial Dataset Shape :", df.shape)
print(df.head())

print("\n================ MISSING VALUES ================\n")
print(df.isnull().sum())

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title("Missing Value Heatmap")
plt.show()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)


duplicates = df.duplicated().sum()
print("\nDuplicate Rows Found :", duplicates)

df = df.drop_duplicates()

print("Dataset Shape After Duplicate Removal :", df.shape)

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Package"])
plt.title("Boxplot Before Outlier Removal (Package)")
plt.show()

Q1 = df["Package"].quantile(0.25)
Q3 = df["Package"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5*IQR
upper_bound = Q3 + 1.5*IQR

df = df[(df["Package"] >= lower_bound) & (df["Package"] <= upper_bound)]

print("\nDataset Shape After Outlier Removal :", df.shape)

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Package"])
plt.title("Boxplot After Outlier Removal (Package)")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df["Package"], kde=True)
plt.title("Distribution of Package After Cleaning")
plt.show()

df = df.drop("filename", axis=1)
plt.figure(figsize=(14,10))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

target_corr = corr_matrix["Package"].sort_values(ascending=False)
print("\nCorrelation of Features with Package:\n")
print(target_corr)

plt.figure(figsize=(10,6))
target_corr.drop("Package").plot(kind='bar')
plt.title("Feature Correlation with Package")
plt.ylabel("Correlation Value")
plt.show()

print("\n================ PREPROCESSING COMPLETED ================\n")
print("Final Clean Dataset Shape :", df.shape)

df.to_csv("student_placement.csv", index=False)