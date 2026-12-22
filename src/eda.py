
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("data/cleaned_employee_attrition.csv")

os.makedirs("assets", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Attrition Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Attrition")
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition (0 = Stayed, 1 = Left)")
plt.ylabel("Number of Employees")
plt.savefig("assets/attrition_distribution.png")
plt.close()

# 2. Attrition by Department
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Department", hue="Attrition")
plt.title("Attrition by Department")
plt.xticks(rotation=15)
plt.savefig("assets/attrition_by_department.png")
plt.close()

# 3. Monthly Income vs Attrition
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Attrition", y="MonthlyIncome")
plt.title("Monthly Income vs Attrition")
plt.savefig("assets/income_vs_attrition.png")
plt.close()

# 4. Overtime vs Attrition
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="OverTime", hue="Attrition")
plt.title("Overtime vs Attrition")
plt.savefig("assets/overtime_vs_attrition.png")
plt.close()

print("EDA completed successfully!")
print("Graphs saved inside assets folder.")
