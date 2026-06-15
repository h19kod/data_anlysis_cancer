import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Global Cancer Analysis", page_icon="🏥", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("global_cancer_patients_2015_2024.csv")
    return df

df = load_data()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["Dashboard", "Analysis", "Models", "Reports"])

year_range = st.sidebar.slider("Year", int(df["Year"].min()), int(df["Year"].max()), (2015, 2024))
cancer_types = st.sidebar.multiselect("Cancer Type", df["Cancer_Type"].unique(), df["Cancer_Type"].unique())
filtered_df = df[(df["Year"].between(year_range[0], year_range[1])) & (df["Cancer_Type"].isin(cancer_types))]

if page == "Dashboard":
    st.title("Global Cancer Patients Dashboard")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Patients", str(len(filtered_df)))
    col2.metric("Avg Cost", str(int(filtered_df["Treatment_Cost_USD"].mean())))
    col3.metric("Avg Survival", str(round(filtered_df["Survival_Years"].mean(), 1)))
    col4.metric("Severity", str(round(filtered_df["Target_Severity_Score"].mean(), 2)))
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Patients by Cancer Type")
        fig = px.bar(filtered_df["Cancer_Type"].value_counts())
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Patients by Stage")
        fig = px.pie(filtered_df["Cancer_Stage"].value_counts())
        st.plotly_chart(fig, use_container_width=True)

elif page == "Analysis":
    st.title("Data Analysis")
    st.subheader("Age Distribution")
    fig = px.histogram(filtered_df, x="Age")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Survival by Cancer Type")
    survival = filtered_df.groupby("Cancer_Type")["Survival_Years"].mean().sort_values(ascending=False)
    fig = px.bar(x=survival.index, y=survival.values)
    st.plotly_chart(fig, use_container_width=True)

elif page == "Models":
    st.title("Machine Learning")
    if st.button("Train Models"):
        with st.spinner("Training..."):
            feature_cols = ["Age", "Genetic_Risk", "Air_Pollution", "Alcohol_Use", "Smoking", "Obesity_Level", "Treatment_Cost_USD"]
            X = filtered_df[feature_cols].fillna(filtered_df[feature_cols].median())
            y = filtered_df["Survival_Years"]
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_scaled, y)
            st.success("Model trained!")
            importance = pd.DataFrame({"Feature": feature_cols, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
            fig = px.bar(importance, x="Importance", y="Feature", orientation="h")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Reports":
    st.title("Reports")
    best = filtered_df.groupby("Cancer_Type")["Survival_Years"].mean().idxmax()
    worst = filtered_df.groupby("Cancer_Type")["Survival_Years"].mean().idxmin()
    st.info(f"Best Survival: {best}")
    st.info(f"Worst Survival: {worst}")
    st.dataframe(filtered_df.describe())
