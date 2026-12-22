
import pandas as pd

# Load dataset
df = pd.read_csv("data/employee_attrition.csv")

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
duplicates = df.duplicated().sum()
print("Duplicate Records:", duplicates)

df = df.drop_duplicates()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Save cleaned dataset
df.to_csv("data/cleaned_employee_attrition.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)
print("Cleaned dataset saved successfully!")
