import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

st.set_page_config(layout="wide")

# LOAD DATA

df = pd.read_csv("SeoulBikeData.csv", encoding='latin1')

# CLEAN COLUMN NAMES
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")

# HANDLE DATE
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# DROP NULLS
df.dropna(inplace=True)

# SIDEBAR FILTERS

st.sidebar.header("🎛️ Filters")

if 'Seasons' in df.columns:
    season_filter = st.sidebar.multiselect(
        "Select Season",
        options=df['Seasons'].unique(),
        default=df['Seasons'].unique()
    )
    df = df[df['Seasons'].isin(season_filter)]

if 'Date' in df.columns:
    date_range = st.sidebar.date_input(
        "Select Date Range",
        [df['Date'].min(), df['Date'].max()]
    )
    if len(date_range) == 2:
        df = df[(df['Date'] >= pd.to_datetime(date_range[0])) &
                (df['Date'] <= pd.to_datetime(date_range[1]))]

# TITLE

st.title("🚲 Smart Bike Demand Dashboard")

st.subheader("Problem Statement")

st.write("""
The objective is to analyze how weather conditions, seasons, and environmental 
factors influence bike rental demand and to build a predictive model that can 
estimate future bike usage.
""")


# DATA COLLECTION

st.subheader("📂 Data Collection")

st.write("""
The dataset contains daily records of bike rentals along with weather and seasonal data 
such as temperature, humidity, wind speed, and visibility.
""")



# KPI METRICS


st.subheader("📊 Key Metrics")

# CREATE COLUMNS FIRST
col1, col2, col3 = st.columns(3)

if 'Rented_Bike_Count' in df.columns:

    # Ensure numeric + remove NaN
    df['Rented_Bike_Count'] = pd.to_numeric(df['Rented_Bike_Count'], errors='coerce')
    df = df.dropna(subset=['Rented_Bike_Count'])

    total = df['Rented_Bike_Count'].sum()
    avg = df['Rented_Bike_Count'].mean()
    max_val = df['Rented_Bike_Count'].max()

    col1.metric("Total Rentals", int(total) if pd.notna(total) else 0)
    col2.metric("Average Rentals", int(avg) if pd.notna(avg) else 0)
    col3.metric("Max Rentals", int(max_val) if pd.notna(max_val) else 0)

# VISUALIZATIONS

st.subheader("📈 Visual Analysis")

col1, col2 = st.columns(2)

# Histogram
with col1:
    fig1, ax1 = plt.subplots()
    sns.histplot(df['Rented_Bike_Count'], kde=True, ax=ax1)
    st.pyplot(fig1)

# Scatter
with col2:
    if 'Temperature(°C)' in df.columns:
        fig2, ax2 = plt.subplots()
        sns.scatterplot(x='Temperature(°C)', y='Rented_Bike_Count', data=df, ax=ax2)
        st.pyplot(fig2)

# Boxplot
if 'Seasons' in df.columns:
    st.subheader("Season vs Rentals")
    fig3, ax3 = plt.subplots()
    sns.boxplot(x='Seasons', y='Rented_Bike_Count', data=df, ax=ax3)
    st.pyplot(fig3)

# Heatmap
st.subheader("Correlation Heatmap")
fig4, ax4 = plt.subplots(figsize=(10,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, ax=ax4)
st.pyplot(fig4)

# MACHINE LEARNING MODEL

st.subheader("🔮 Bike Demand Prediction")

# Select features
features = ['Temperature(°C)', 'Humidity(%)', 'Wind_speed_(m/s)', 'Visibility_(10m)']

# Check if all features exist
features = [col for col in features if col in df.columns]

if len(features) > 0 and 'Rented_Bike_Count' in df.columns:

    X = df[features]
    y = df['Rented_Bike_Count']

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Model
    model = RandomForestRegressor()
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    st.write(f"Model RMSE: {rmse:.2f}")

  
    # USER INPUT FOR PREDICTION

    st.subheader("🎯 Predict Bike Demand")

    user_input = {}
    for feature in features:
        user_input[feature] = st.number_input(f"Enter {feature}", value=float(df[feature].mean()))

    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)

    st.success(f"Predicted Bike Rentals: {int(prediction[0])}")

else:
    st.warning("Required columns for prediction not found.")


# INSIGHTS

st.subheader("💡 Insights")

st.write("""
- Rentals increase with temperature.
- Seasonal patterns strongly influence demand.
- Environmental conditions impact usage significantly.
- ML model can predict demand with reasonable accuracy.
""")

# CONCLUSION

st.subheader("✅ Conclusion")

st.write("""
This smart dashboard provides real-time analysis and prediction of bike demand. 
It can help in optimizing bike allocation and improving urban mobility systems.
""")