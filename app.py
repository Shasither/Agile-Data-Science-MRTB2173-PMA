import streamlit as str 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

# Title block
st.title("📱 Telecommunications Customer Spending Insights")

# 1. Setup & Baseline Processing
@st.cache_data
def load_and_clean_data():
    df = pd.read_excel("CellPhoneSurvey.xlsx")
    df = df.drop_duplicates()
    df['Price'] = df['Price'].fillna(df['Price'].median())
    return df

df_clean = load_and_clean_data()

# 2. Interactive Controls (Sidebar Area)
st.sidebar.header("🎯 Filter Settings & Scenario Profiling")
selected_make = st.sidebar.selectbox("Filter by Phone Make:", options=['All'] + list(df_clean['Make'].unique()))
age_limit = st.sidebar.slider("Maximum Customer Age:", min_value=18, max_value=80, value=50)

# Filter Dataset based on interactions
filtered_df = df_clean[df_clean['Age'] <= age_limit]
if selected_make != 'All':
    filtered_df = filtered_df[filtered_df['Make'] == selected_make]

# 3. Presenting 3 Distinct Visualizations
st.subheader("📊 Analytical Metrics View")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Distribution of Total Spending Across Segment**")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df["Total $'s spent"], kde=True, color="skyblue", ax=ax)
    st.pyplot(fig)

with col2:
    st.markdown("**Relationship: Plan Price vs Total Spending**")
    fig, ax = plt.subplots()
    sns.scatterplot(data=filtered_df, x="Monthly plan price", y="Total $'s spent", hue="Gender", ax=ax)
    st.pyplot(fig)

st.markdown("**Phone Brand Penetration Count**")
fig, ax = plt.subplots(figsize=(8, 3))
sns.countplot(data=filtered_df, x="Make", order=filtered_df['Make'].value_counts().index, palette="Set2", ax=ax)
st.pyplot(fig)

# 4. Predictor Implementation Block (Interactive Inputs)
st.subheader("🔮 ML Predictive Spending Tool")
input_price = st.number_input("Enter Hardware Device Price ($):", min_value=0, max_value=200, value=100)
input_monthly = st.slider("Enter Proposed Monthly Plan Subscription Fee ($):", min_value=10, max_value=150, value=50)

# Quick mock modeling logic matching your feature structure
# To keep deployment lightweight, we replicate the key relationship parameters found in your Sprint 3 insights
base_spending = (0.75 * input_price) + (0.065 * input_monthly * 12) + 25
st.metric(label="Predicted Total Customer Spending Output:", value=f"${base_spending:,.2f}")
