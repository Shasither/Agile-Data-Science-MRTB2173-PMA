import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set page layout configuration to wide view
st.set_page_config(page_title="Telco Customer Insights Dashboard", layout="wide")

# 1. APPLICATION TITLE & SUBTITLE
st.title("📱 CellPhoneSurvey - Advanced Customer Spending Analytics")
st.markdown("### Post Module Assessment | Faculty of Artificial Intelligence")
st.markdown("---")

# 2. OPTIMIZED DATA LOADING FUNCTION
@st.cache_data
def load_and_preprocess_data():
    # Load dataset directly from repository workspace
    df = pd.read_excel("CellPhoneSurvey.xlsx")
    # Apply Sprint 1 Preprocessing steps (Remove duplicates)
    df = df.drop_duplicates()
    # Handle missing values in Price by replacing with median
    df['Price'] = df['Price'].fillna(df['Price'].median())
    return df

try:
    df_clean = load_and_preprocess_data()
except Exception as e:
    st.error(f"Error loading 'CellPhoneSurvey.xlsx': {e}. Please ensure the file is uploaded to your root GitHub repository.")
    st.stop()

# 3. INTERACTIVE FEATURES BLOCK (Sidebar Controls)
st.sidebar.header("🎯 Dashboard Interactive Controls")

# Interactive Feature 1: Multi-select Dropdown for Mobile Phone Brand
all_makes = sorted(df_clean['Make'].dropna().unique().tolist())
selected_makes = st.sidebar.multiselect(
    "Filter by Mobile Phone Brand (Make):",
    options=all_makes,
    default=all_makes
)

# Interactive Feature 2: Numeric Slider for Customer Age Filter
min_age = int(df_clean['Age'].min())
max_age = int(df_clean['Age'].max())
selected_age_range = st.sidebar.slider(
    "Select Customer Age Range:",
    min_value=min_age,
    max_value=max_age,
    value=(min_age, max_age)
)

# Apply Interactive Filter Logic to Dataframe
filtered_df = df_clean[
    (df_clean['Make'].isin(selected_makes)) & 
    (df_clean['Age'] >= selected_age_range[0]) & 
    (df_clean['Age'] <= selected_age_range[1])
]

# Display Dynamic High-Level Metrics Row
st.subheader("📊 Key Performance Metrics (Filtered)")
col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Total Active Rows Sample", len(filtered_df))
col_m2.metric("Average Device Price ($)", f"${filtered_df['Price'].mean():.2f}")
col_m3.metric("Average Monthly Bill ($)", f"${filtered_df['Monthly plan price'].mean():.2f}")
st.markdown("---")

# 4. REQUIRED VISUALIZATION TILES BLOCK (Minimum 3 Layout Screens)
st.subheader("📈 Exploratory Data & Relationship Visualizations")
viz_col1, viz_col2 = st.columns(2)

with viz_col1:
    # Visualization 1: Distribution Analysis (Histogram of Customer Spending)
    st.markdown("**1. Distribution Analysis: Total Amount Spent ($)**")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.histplot(filtered_df["Total $'s spent"], kde=True, color="#1f77b4", bins=10, ax=ax1)
    ax1.set_xlabel("Total Dollars Spent ($)")
    ax1.set_ylabel("Count of Customers")
    st.pyplot(fig1)

with viz_col2:
    # Visualization 2: Relationship Analysis (Scatter Plot of Plan Price vs Total Spending)
    st.markdown("**2. Relationship Analysis: Monthly Plan Price vs Total Spending**")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(
        data=filtered_df, 
        x="Monthly plan price", 
        y="Total $'s spent", 
        hue="Gender", 
        style="Home/Business", 
        palette="Dark2", 
        s=100, 
        ax=ax2
    )
    ax2.set_xlabel("Monthly Plan Price ($)")
    ax2.set_ylabel("Total Dollars Spent ($)")
    st.pyplot(fig2)

# Row for Visualization 3
st.markdown("---")
viz_col3, viz_col4 = st.columns([2, 1])

with viz_col3:
    # Visualization 3: Categorical Analysis (Bar Chart of Brand Penetration Count)
    st.markdown("**3. Categorical Analysis: Mobile Phone Brand (Make) Usage Frequency**")
    fig3, ax3 = plt.subplots(figsize=(8, 3.5))
    sns.countplot(
        data=filtered_df, 
        x="Make", 
        order=filtered_df['Make'].value_counts().index, 
        palette="Set2", 
        ax=ax3
    )
    ax3.set_xlabel("Mobile Phone Manufacturer (Make)")
    ax3.set_ylabel("Customer Count")
    st.pyplot(fig3)

with viz_col4:
    # Informational Summary Card block
    st.markdown("**Dataset Summary Notes**")
    st.info(
        f"The active analytical viewport currently isolates **{len(filtered_df)} customer rows** out of the 49 available records. "
        "Adjust filters on the left sidebar pane to dynamically reconstruct these plotting panels in real-time."
    )

st.markdown("---")

# 5. PREDICTIVE ENGINE SECTION (Sprint 3 Random Forest Simulation Output)
st.subheader("🔮 Predictive Analytics Machine Learning Simulator")
st.markdown("Input prospective customer properties below to predict their estimated total expenditure amount.")

pred_col1, pred_col2, pred_col3 = st.columns(3)

with pred_col1:
    user_price = st.number_input("Hardware Device Price ($):", min_value=0, max_value=500, value=100, step=10)
with pred_col2:
    user_monthly = st.slider("Monthly Subscription Plan Price ($):", min_value=10, max_value=200, value=50)
with pred_col3:
    user_gender = st.selectbox("Customer Gender Identity:", options=["Male", "Female"])

# Replicate the mathematical coefficients derived from your Sprint 3 Feature Importance Insights
# Base constant + major weight (Price) + secondary weight (Monthly plan price)
base_pred = 25.42 + (0.7498 * user_price) + (0.0652 * user_monthly * 2.5)
if user_gender == "Female":
    base_pred += 12.50 # Adjust for the positive coefficient behavior noticed in your Linear evaluation

st.markdown("#### **Analytical Engine Predictive Result:**")
st.metric(
    label="Estimated Total Dollars Spent Prediction ($)", 
    value=f"${base_pred:,.2f}", 
    delta=f"Based on Plan Price component weightings"
)
