
import pandas as pd

# Load dataset
df = pd.read_csv("data/employee_attrition.csv")

print("\n========== DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nAttrition Distribution:")
print(df["Attrition"].value_counts())
