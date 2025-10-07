import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import re
import datetime

st.set_page_config(page_title="Malaria Forecast & Prediction App", layout="wide")

# ===============================
# LOAD AND CLEAN DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv("malaria.csv")

    # Extract start date from 'periodname' column (e.g., "Week 1 2024-01-01 - 2024-01-07")
    if 'periodname' in df.columns:
        df['period_start'] = df['periodname'].apply(
            lambda x: re.search(r'\d{4}-\d{2}-\d{2}', str(x)).group(0)
            if pd.notnull(x) and re.search(r'\d{4}-\d{2}-\d{2}', str(x))
            else None
        )
        df['period_start'] = pd.to_datetime(df['period_start'], errors='coerce')
    else:
        st.error("No 'periodname' column found in dataset.")
    
    # Drop rows without date or location
    df = df.dropna(subset=['period_start', 'organisationunitname'])

    # Fill missing numeric values
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col] = df[col].fillna(0)

    return df

df = load_data()

st.title("🦟 Malaria Forecast & Prediction App")
st.markdown("Analyze malaria cases, trends, and forecast future cases across locations and time.")

# ===============================
# SIDEBAR FILTERS
# ===============================
st.sidebar.header("Filters")
locations = sorted(df['organisationunitname'].dropna().unique().tolist())
selected_loc = st.sidebar.selectbox("Select Subcounty / Location", ["All"] + locations)

if selected_loc != "All":
    df = df[df['organisationunitname'] == selected_loc]

# ===============================
# SHOW DATA PREVIEW
# ===============================
st.subheader("📋 Data Preview")
st.dataframe(df.head(10))

# ===============================
# TREND ANALYSIS
# ===============================
st.subheader("📈 Malaria Case Trends Over Time")

# Pick main malaria positive columns
case_columns = [
    'MOH 505 Rev 2020_Malaria Microscopy Positive',
    'MOH 505 Rev 2020_Malaria mRDT Positive'
]
existing_case_cols = [c for c in case_columns if c in df.columns]

if existing_case_cols:
    df['Total_Positive'] = df[existing_case_cols].sum(axis=1)
    trend_df = df.groupby('period_start')['Total_Positive'].sum().reset_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(trend_df['period_start'], trend_df['Total_Positive'], marker='o')
    ax.set_title(f"Malaria Cases Trend - {selected_loc}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Positive Cases")
    st.pyplot(fig)
else:
    st.warning("No malaria positive columns found for trend analysis.")

# ===============================
# MODEL TRAINING AND FORECASTING
# ===============================
st.subheader("🔮 Forecasting Future Malaria Cases")

if 'Total_Positive' not in df.columns:
    st.info("Preparing data for forecasting...")
    df['Total_Positive'] = df[existing_case_cols].sum(axis=1)

# Convert date to numeric feature for regression
df = df.sort_values('period_start')
df['days'] = (df['period_start'] - df['period_start'].min()).dt.days

X = df[['days']]
y = df['Total_Positive']

if len(df) > 5:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Model evaluation
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    st.write(f"**Model Mean Absolute Error:** {mae:.2f}")

    # Forecast next 4 weeks (28 days)
    last_day = df['days'].max()
    future_days = np.arange(last_day + 7, last_day + 28 + 7, 7)
    future_dates = [df['period_start'].max() + datetime.timedelta(days=int(i - last_day)) for i in future_days]
    future_preds = model.predict(future_days.reshape(-1, 1))

    forecast_df = pd.DataFrame({
        'period_start': future_dates,
        'Forecasted_Cases': np.round(future_preds)
    })

    # Combine historical + forecast
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(df['period_start'], df['Total_Positive'], label="Historical Cases", marker='o')
    ax2.plot(forecast_df['period_start'], forecast_df['Forecasted_Cases'], label="Forecasted Cases", marker='x', linestyle='--')
    ax2.legend()
    ax2.set_title(f"Malaria Cases Forecast - {selected_loc}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Cases")
    st.pyplot(fig2)

    st.write("### 📅 Forecasted Weekly Cases")
    st.dataframe(forecast_df)
else:
    st.warning("Not enough data for forecasting (need at least 6 records).")

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.caption("Developed by Janet Ojijo — Malaria Forecast & Prediction App")
