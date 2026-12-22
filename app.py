
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.04);
}

[data-testid="stSidebar"] {
    background-color: #14243a;
}

[data-testid="stSidebar"] * {
    color: white;
}

h1 {
    color: #14243a;
    font-weight: 700;
}

h2, h3 {
    color: #243b53;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/attrition_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/employee_attrition_features.csv")


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()


# ==========================================
# DATA VALIDATION
# ==========================================

if "Attrition" not in df.columns:
    st.error("Attrition column is missing from dataset.")
    st.stop()

if df.empty:
    st.error("Dataset is empty.")
    st.stop()


# ==========================================
# PREDICTION AND RISK CLASSIFICATION
# ==========================================

X = df.drop(columns=["Attrition"])
y = df["Attrition"]

try:
    probabilities = model.predict_proba(X)[:, 1] * 100

except Exception as e:
    st.error(f"Prediction error: {e}")
    st.stop()


results = df.copy()

results["Risk Probability"] = probabilities


def risk_category(value):

    if value < 30:
        return "Low"

    elif value <= 60:
        return "Medium"

    else:
        return "High"


results["Risk Category"] = (
    results["Risk Probability"].apply(risk_category)
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 PEOPLE ANALYTICS")

st.sidebar.caption(
    "EMPLOYEE INTELLIGENCE PLATFORM"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Employee Risk Analysis",
        "Department Analytics",
        "Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Project Information**"
)

st.sidebar.caption(
    "Machine Learning Based Employee Attrition Prediction"
)

st.sidebar.caption(
    "Unified Mentor Internship"
)


# ==========================================
# MAIN HEADER
# ==========================================

st.title("Employee Attrition Intelligence")

st.markdown(
    "An intelligent analytics platform to understand "
    "employee attrition patterns, identify potential risks "
    "and support better workforce planning."
)

st.divider()


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("Executive Overview")

    total = len(results)

    left = int(y.sum())

    stayed = total - left

    attrition_rate = (
        left / total * 100
    )

    high_risk = (
        results["Risk Category"] == "High"
    ).sum()

    medium_risk = (
        results["Risk Category"] == "Medium"
    ).sum()

    low_risk = (
        results["Risk Category"] == "Low"
    ).sum()

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Employees",
        f"{total:,}"
    )

    c2.metric(
        "Employees Left",
        f"{left:,}"
    )

    c3.metric(
        "Attrition Rate",
        f"{attrition_rate:.2f}%"
    )

    c4.metric(
        "High Risk Employees",
        f"{high_risk:,}"
    )

    st.divider()

    # CHARTS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Actual Employee Status")

        status_data = pd.DataFrame({
            "Status": ["Stayed", "Left"],
            "Employees": [stayed, left]
        })

        fig = px.pie(
            status_data,
            names="Status",
            values="Employees",
            hole=0.55,
            title="Employee Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Predicted Risk Distribution")

        risk_data = pd.DataFrame({
            "Risk": ["Low", "Medium", "High"],
            "Employees": [
                low_risk,
                medium_risk,
                high_risk
            ]
        })

        fig = px.bar(
            risk_data,
            x="Risk",
            y="Employees",
            color="Risk",
            title="Employee Risk Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Key Business Observations")

    st.write(
        f"• Total employee records: {total}"
    )

    st.write(
        f"• Employees who left: {left}"
    )

    st.write(
        f"• Employees who stayed: {stayed}"
    )

    st.write(
        f"• Employees classified as high risk: {high_risk}"
    )

    st.info(
        "Risk categories are generated using the trained "
        "machine learning model."
    )


# ==========================================
# PAGE 2: EMPLOYEE RISK ANALYSIS
# ==========================================

elif page == "Employee Risk Analysis":

    st.subheader("Individual Employee Risk Assessment")

    # EMPLOYEE SELECTION

    selected = st.selectbox(
        "Select Employee Record",
        options=list(results.index),
        format_func=lambda x: f"Employee {x + 1}"
    )

    employee = results.loc[selected]

    probability = float(
        employee["Risk Probability"]
    )

    risk = employee["Risk Category"]

    # RISK METRICS

    c1, c2 = st.columns(2)

    c1.metric(
        "Attrition Probability",
        f"{probability:.2f}%"
    )

    c2.metric(
        "Risk Category",
        risk
    )

    st.progress(
        min(max(int(probability), 0), 100)
    )

    st.caption(
        "Probability represents the model's estimated "
        "likelihood of attrition."
    )

    st.divider()

    # EMPLOYEE PROFILE

    st.subheader("Employee Profile")

    profile_cols = [
        "Age",
        "Department",
        "JobRole",
        "MonthlyIncome",
        "YearsAtCompany",
        "JobSatisfaction",
        "OverTime",
        "WorkLifeBalance"
    ]

    available_cols = [
        col for col in profile_cols
        if col in employee.index
    ]

    # FIXED: DISPLAY MIXED DATA TYPES SAFELY

    profile_data = pd.DataFrame({
        "Employee Detail": available_cols,
        "Value": [
            str(employee[col])
            for col in available_cols
        ]
    })

    st.dataframe(
        profile_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # RISK GAUGE

    st.subheader("Employee Risk Score")

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            title={
                "text": "Attrition Probability (%)"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "steps": [
                    {
                        "range": [0, 30],
                        "color": "#d1fae5"
                    },
                    {
                        "range": [30, 60],
                        "color": "#fef3c7"
                    },
                    {
                        "range": [60, 100],
                        "color": "#fee2e2"
                    }
                ]
            }
        )
    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    st.warning(
        "This is a model-generated estimate for analysis. "
        "It should not be used as the sole basis for "
        "employment decisions."
    )


# ==========================================
# PAGE 3: DEPARTMENT ANALYTICS
# ==========================================

elif page == "Department Analytics":

    st.subheader("Department-wise Attrition Analytics")

    department = results.groupby(
        "Department"
    ).agg(
        Total_Employees=("Attrition", "count"),
        Actual_Attrition=("Attrition", "sum"),
        Average_Risk=("Risk Probability", "mean")
    ).reset_index()

    department["Actual Attrition Rate"] = (
        department["Actual_Attrition"]
        / department["Total_Employees"] * 100
    )

    # DEPARTMENT FILTER

    selected_department = st.selectbox(
        "Select Department",
        ["All"] + sorted(
            results["Department"].dropna().unique().tolist()
        )
    )

    if selected_department != "All":

        filtered = results[
            results["Department"] == selected_department
        ]

        department_filtered = department[
            department["Department"] == selected_department
        ]

    else:

        filtered = results
        department_filtered = department

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            department_filtered,
            x="Department",
            y="Actual Attrition Rate",
            color="Department",
            title="Actual Attrition Rate (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            department_filtered,
            x="Department",
            y="Average_Risk",
            color="Department",
            title="Average Predicted Risk (%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Department Summary")

    st.dataframe(
        department_filtered,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Selected Department Employee Records")

    st.dataframe(
        filtered[
            [
                "Age",
                "Department",
                "JobRole",
                "Risk Probability",
                "Risk Category"
            ]
        ],
        use_container_width=True
    )


# ==========================================
# PAGE 4: MODEL INSIGHTS
# ==========================================

elif page == "Model Insights":

    st.subheader("Machine Learning Model Insights")

    trained_model = model.named_steps["model"]

    preprocessor = model.named_steps["preprocessing"]

    st.write(
        "**Selected Model:**",
        type(trained_model).__name__
    )

    st.write(
        "**Target Variable:** Attrition"
    )

    st.write(
        "**Output:** Employee Attrition Probability"
    )

    st.divider()

    st.subheader("Feature Importance")

    try:

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        if hasattr(
            trained_model,
            "feature_importances_"
        ):

            importance = (
                trained_model.feature_importances_
            )

        elif hasattr(
            trained_model,
            "coef_"
        ):

            importance = abs(
                trained_model.coef_[0]
            )

        else:

            importance = None

        if importance is not None:

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            })

            importance_df = (
                importance_df
                .sort_values(
                    "Importance",
                    ascending=False
                )
                .head(15)
            )

            fig = px.bar(
                importance_df.sort_values(
                    "Importance"
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Important Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "Feature importance is not available "
                "for this model."
            )

    except Exception as e:

        st.warning(
            f"Unable to calculate feature importance: {e}"
        )

    st.divider()

    st.subheader("Risk Classification Rules")

    st.write("Low Risk: Below 30%")

    st.write("Medium Risk: 30% to 60%")

    st.write("High Risk: Above 60%")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Employee Attrition Prediction System<br>
        Machine Learning | People Analytics<br>
        Developed as part of Unified Mentor Internship
    </div>
    """,
    unsafe_allow_html=True
)
