
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_employee_attrition.csv")

# 1. Income to Experience Ratio
df["IncomeExperienceRatio"] = (
    df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)
)

# 2. Promotion Delay
df["PromotionDelay"] = (
    df["YearsAtCompany"] - df["YearsSinceLastPromotion"]
)

# 3. Engagement Score
df["EngagementScore"] = (
    df["EnvironmentSatisfaction"]
    + df["JobInvolvement"]
    + df["JobSatisfaction"]
    + df["RelationshipSatisfaction"]
    + df["WorkLifeBalance"]
)

# 4. Workload Stress Flag
df["WorkloadStress"] = (
    (df["OverTime"] == "Yes") &
    (df["WorkLifeBalance"] <= 2)
).astype(int)

# Save feature-engineered dataset
df.to_csv("data/employee_attrition_features.csv", index=False)

print("Feature Engineering Completed!")
print("New Dataset Shape:", df.shape)
print("\nNew Features:")
print([
    "IncomeExperienceRatio",
    "PromotionDelay",
    "EngagementScore",
    "WorkloadStress"
])
