# Customer Engagement & Product Utilization Analytics
# Streamlit version of the original Google Colab notebook.

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Customer Engagement Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Engagement & Product Utilization Analytics")
st.write(
    "Explore customer engagement, product utilization, churn, "
    "relationship strength, and retention opportunities."
)

st.sidebar.header("Upload dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload the European Bank CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload your European_Bank.csv file using the sidebar to start the analysis.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the uploaded CSV file: {exc}")
    st.stop()

required_columns = [
    "Exited", "HasCrCard", "IsActiveMember", "Geography", "Gender",
    "NumOfProducts", "Age", "CreditScore", "Tenure", "Balance",
    "EstimatedSalary", "CustomerId"
]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error("The uploaded dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

df_clean = df.copy()

st.sidebar.success(f"Dataset loaded: {len(df_clean):,} rows")


# ---------------- CUSTOMER FILTERS ----------------

st.sidebar.header("🔎 Customer Filters")

# Geography filter
geography_options = sorted(df_clean["Geography"].dropna().unique())

selected_geography = st.sidebar.multiselect(
    "Select Geography",
    geography_options,
    default=geography_options
)

# Gender filter
gender_options = sorted(df_clean["Gender"].dropna().unique())

selected_gender = st.sidebar.multiselect(
    "Select Gender",
    gender_options,
    default=gender_options
)

# Age filter
age_range = st.sidebar.slider(
    "Select Age Range",
    int(df_clean["Age"].min()),
    int(df_clean["Age"].max()),
    (int(df_clean["Age"].min()), int(df_clean["Age"].max()))
)

# Product filter
product_options = sorted(df_clean["NumOfProducts"].dropna().unique())

selected_products = st.sidebar.multiselect(
    "Number of Products",
    product_options,
    default=product_options
)

# Engagement filter
engagement = st.sidebar.selectbox(
    "Engagement Status",
    ["All", "Active", "Inactive"]
)

# Churn filter
customer_status = st.sidebar.selectbox(
    "Customer Status",
    ["All", "Retained", "Exited"]
)

# Apply filters
filtered_df = df_clean[
    (df_clean["Geography"].isin(selected_geography)) &
    (df_clean["Gender"].isin(selected_gender)) &
    (df_clean["Age"].between(age_range[0], age_range[1])) &
    (df_clean["NumOfProducts"].isin(selected_products))
].copy()

if engagement == "Active":
    filtered_df = filtered_df[filtered_df["IsActiveMember"] == 1]
elif engagement == "Inactive":
    filtered_df = filtered_df[filtered_df["IsActiveMember"] == 0]

if customer_status == "Retained":
    filtered_df = filtered_df[filtered_df["Exited"] == 0]
elif customer_status == "Exited":
    filtered_df = filtered_df[filtered_df["Exited"] == 1]

df_clean = filtered_df

st.sidebar.metric("Filtered Customers", len(df_clean))

if df_clean.empty:
    st.warning("No customers found. Please change your filters.")
    st.stop()


# -------------------- Dataset overview --------------------
st.header("1. Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df_clean):,}")
c2.metric("Total columns", f"{len(df_clean.columns):,}")
c3.metric("Missing values", f"{int(df_clean.isnull().sum().sum()):,}")
c4.metric("Duplicate rows", f"{int(df_clean.duplicated().sum()):,}")

with st.expander("Preview and descriptive statistics"):
    st.subheader("First five rows")
    st.dataframe(df_clean.head(), use_container_width=True)
    st.subheader("Dataset information")
    info_df = pd.DataFrame({
        "Column": df_clean.columns,
        "Data type": [str(dtype) for dtype in df_clean.dtypes],
        "Missing values": [int(df_clean[col].isnull().sum()) for col in df_clean.columns]
    })
    st.dataframe(info_df, use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(df_clean.describe(include="all").transpose(), use_container_width=True)

# Ensure key analysis columns are numeric
numeric_columns = [
    "Exited", "HasCrCard", "IsActiveMember", "NumOfProducts", "Age",
    "CreditScore", "Tenure", "Balance", "EstimatedSalary"
]
for col in numeric_columns:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

df_clean = df_clean.dropna(subset=["Exited", "HasCrCard", "IsActiveMember",
                                   "NumOfProducts", "Age", "Balance",
                                   "EstimatedSalary"])

# -------------------- Retention summary --------------------
st.header("2. Customer Retention")
churn_rate = df_clean["Exited"].mean() * 100
retention_rate = 100 - churn_rate
retained_count = int((df_clean["Exited"] == 0).sum())
exited_count = int((df_clean["Exited"] == 1).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Retained customers", f"{retained_count:,}")
c2.metric("Exited customers", f"{exited_count:,}")
c3.metric("Retention rate", f"{retention_rate:.2f}%")
c4.metric("Churn rate", f"{churn_rate:.2f}%")

fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df_clean, x="Exited", ax=ax)
ax.set_title("Customer Churn Distribution")
ax.set_xlabel("Customer status")
ax.set_ylabel("Number of customers")
ax.set_xticks([0, 1], ["Retained", "Exited"])
st.pyplot(fig)
plt.close(fig)

# -------------------- Engagement --------------------
st.header("3. Customer Engagement Analysis")
fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df_clean, x="IsActiveMember", hue="Exited", ax=ax)
ax.set_title("Customer Engagement vs Churn")
ax.set_xlabel("Active member (0 = Inactive, 1 = Active)")
ax.set_ylabel("Number of customers")
ax.legend(title="Exited", labels=["Retained", "Exited"])
st.pyplot(fig)
plt.close(fig)

activity_analysis = df_clean.groupby("IsActiveMember").agg(
    Total_Customers=("Exited", "count"),
    Exited=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)
activity_analysis["Churn_Rate"] *= 100
activity_analysis["Retention_Rate"] = 100 - activity_analysis["Churn_Rate"]
st.subheader("Churn and retention by engagement")
st.dataframe(activity_analysis.round(2), use_container_width=True)

# -------------------- Product utilization --------------------
st.header("4. Product Utilization Analysis")
fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df_clean, x="NumOfProducts", hue="Exited", ax=ax)
ax.set_title("Number of Products vs Customer Churn")
ax.set_xlabel("Number of products")
ax.set_ylabel("Number of customers")
ax.legend(title="Exited", labels=["Retained", "Exited"])
st.pyplot(fig)
plt.close(fig)

product_analysis = df_clean.groupby("NumOfProducts").agg(
    Total_Customers=("Exited", "count"),
    Exited=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)
product_analysis["Churn_Rate"] *= 100
product_analysis["Retention_Rate"] = 100 - product_analysis["Churn_Rate"]
st.subheader("Churn and retention by product count")
st.dataframe(product_analysis.round(2), use_container_width=True)

# -------------------- Balance and card analysis --------------------
st.header("5. Financial and Credit Card Analysis")
left, right = st.columns(2)

with left:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df_clean, x="IsActiveMember", y="Balance", ax=ax)
    ax.set_title("Account Balance vs Customer Engagement")
    ax.set_xlabel("Active member (0 = Inactive, 1 = Active)")
    ax.set_ylabel("Account balance")
    st.pyplot(fig)
    plt.close(fig)

with right:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df_clean, x="HasCrCard", hue="Exited", ax=ax)
    ax.set_title("Credit Card Ownership vs Customer Churn")
    ax.set_xlabel("Credit card (0 = No, 1 = Yes)")
    ax.set_ylabel("Number of customers")
    ax.legend(title="Exited", labels=["Retained", "Exited"])
    st.pyplot(fig)
    plt.close(fig)

card_analysis = df_clean.groupby("HasCrCard").agg(
    Total_Customers=("Exited", "count"),
    Exited=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)
card_analysis["Churn_Rate"] *= 100
card_analysis["Retention_Rate"] = 100 - card_analysis["Churn_Rate"]
st.subheader("Credit card ownership and retention")
st.dataframe(card_analysis.round(2), use_container_width=True)

fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df_clean, x="Exited", y="Age", ax=ax)
ax.set_title("Age Distribution by Customer Churn")
ax.set_xlabel("Exited (0 = Retained, 1 = Exited)")
ax.set_ylabel("Age")
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df_clean, x="EstimatedSalary", y="Balance", hue="Exited",
                alpha=0.6, ax=ax)
ax.set_title("Estimated Salary vs Account Balance")
ax.set_xlabel("Estimated salary")
ax.set_ylabel("Account balance")
st.pyplot(fig)
plt.close(fig)

# -------------------- Segmentation --------------------
st.header("6. Customer Engagement Segmentation")
positive_balances = df_clean.loc[df_clean["Balance"] > 0, "Balance"]
high_balance_threshold = (
    positive_balances.quantile(0.75) if not positive_balances.empty else 0
)

def classify_customer(row):
    if row["IsActiveMember"] == 1 and row["NumOfProducts"] >= 2:
        return "Active Engaged"
    elif row["IsActiveMember"] == 1 and row["NumOfProducts"] == 1:
        return "Active Low-Product"
    elif row["IsActiveMember"] == 0 and row["Balance"] >= high_balance_threshold:
        return "Inactive High-Value"
    return "Inactive Other"

df_clean["Engagement_Category"] = df_clean.apply(classify_customer, axis=1)

segment_counts = df_clean["Engagement_Category"].value_counts().rename_axis(
    "Engagement_Category"
).reset_index(name="Customers")
st.dataframe(segment_counts, use_container_width=True)

fig, ax = plt.subplots(figsize=(9, 4))
sns.countplot(data=df_clean, y="Engagement_Category",
              order=df_clean["Engagement_Category"].value_counts().index, ax=ax)
ax.set_title("Customer Engagement Segmentation")
ax.set_xlabel("Number of customers")
ax.set_ylabel("Customer category")
st.pyplot(fig)
plt.close(fig)

segment_analysis = df_clean.groupby("Engagement_Category").agg(
    Total_Customers=("Exited", "count"),
    Exited=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)
segment_analysis["Churn_Rate"] *= 100
segment_analysis["Retention_Rate"] = 100 - segment_analysis["Churn_Rate"]
st.subheader("Churn and retention by customer segment")
st.dataframe(segment_analysis.round(2), use_container_width=True)

premium_disengaged = df_clean[
    (df_clean["IsActiveMember"] == 0) &
    (df_clean["Balance"] >= high_balance_threshold)
]
high_balance_customers = df_clean[df_clean["Balance"] >= high_balance_threshold]
high_balance_disengagement = (
    (high_balance_customers["IsActiveMember"] == 0).mean() * 100
    if not high_balance_customers.empty else 0
)

c1, c2 = st.columns(2)
c1.metric("High-balance threshold", f"{high_balance_threshold:,.2f}")
c2.metric("Premium disengaged customers", f"{len(premium_disengaged):,}")
st.metric("High-balance customer disengagement rate", f"{high_balance_disengagement:.2f}%")

with st.expander("View premium disengaged customer sample"):
    sample_columns = [c for c in [
        "CustomerId", "Geography", "Age", "Balance",
        "NumOfProducts", "EstimatedSalary", "Exited"
    ] if c in df_clean.columns]
    st.dataframe(premium_disengaged[sample_columns].head(10), use_container_width=True)

# -------------------- Relationship strength --------------------
st.header("7. Relationship Strength Analysis")
df_clean["Relationship_Strength_Index"] = (
    50 * df_clean["IsActiveMember"] +
    50 * (df_clean["NumOfProducts"] - 1) / 3
)

def relationship_category(score):
    if score >= 75:
        return "Strong Relationship"
    elif score >= 40:
        return "Moderate Relationship"
    return "Weak Relationship"

df_clean["Relationship_Category"] = (
    df_clean["Relationship_Strength_Index"].apply(relationship_category)
)

relationship_analysis = df_clean.groupby("Relationship_Category").agg(
    Total_Customers=("Exited", "count"),
    Exited=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)
relationship_analysis["Churn_Rate"] *= 100
relationship_analysis["Retention_Rate"] = 100 - relationship_analysis["Churn_Rate"]
st.dataframe(relationship_analysis.round(2), use_container_width=True)

# -------------------- KPI summary --------------------
st.header("8. Key Performance Indicators")
engagement_retention = df_clean.groupby("IsActiveMember")["Exited"].apply(
    lambda x: (1 - x.mean()) * 100
)
card_stickiness = df_clean.groupby("HasCrCard")["Exited"].apply(
    lambda x: (1 - x.mean()) * 100
)

kpi_summary = pd.DataFrame({
    "KPI": [
        "Overall Churn Rate",
        "Overall Retention Rate",
        "High-Balance Disengagement Rate",
        "Credit Card Retention (Cardholders)",
        "Active Customer Retention",
        "Inactive Customer Retention"
    ],
    "Value (%)": [
        churn_rate,
        retention_rate,
        high_balance_disengagement,
        card_stickiness.get(1, np.nan),
        engagement_retention.get(1, np.nan),
        engagement_retention.get(0, np.nan)
    ]
})
st.dataframe(kpi_summary.round(2), use_container_width=True)

# -------------------- Downloads --------------------
st.header("9. Download Analysis Results")
cleaned_csv = df_clean.to_csv(index=False).encode("utf-8")
kpi_csv = kpi_summary.to_csv(index=False).encode("utf-8")
product_csv = product_analysis.round(2).to_csv().encode("utf-8")
relationship_csv = relationship_analysis.round(2).to_csv().encode("utf-8")

d1, d2, d3, d4 = st.columns(4)
d1.download_button("Download cleaned dataset", cleaned_csv,
                   "European_Bank_Cleaned_Analysis.csv", "text/csv")
d2.download_button("Download KPI summary", kpi_csv,
                   "Customer_Retention_KPI_Summary.csv", "text/csv")
d3.download_button("Download product analysis", product_csv,
                   "Product_Utilization_Analysis.csv", "text/csv")
d4.download_button("Download relationship analysis", relationship_csv,
                   "Relationship_Analysis.csv", "text/csv")

st.success("Analysis completed successfully.")
st.caption("Note: These results describe patterns in the uploaded dataset and do not by themselves establish causation.")
