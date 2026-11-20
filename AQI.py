import streamlit as st 
import matplotlib.pyplot as plt
from datetime import date
import numpy as np
import pandas as pd
from sklearn import tree

# --- STYLE ---
st.set_page_config(page_title="Benzene Predictor", layout="wide")
st.markdown("""
    <style>
    .stApp { background-color: white; color: black; }
    .stNumberInput div div input { background-color: #1e293b !important; color: white !important; }
    </style>
    """, unsafe_allow_html=True)
with st.sidebar:
    st.title("Chemical Engineers' Learning League (ChELL)")
    st.image("chell.png.PNG",width=200)
    st.title("🦅 House Falcons")
    st.info("Virtual Sensor Deployment Project")
    st.markdown("---")
    st.write("### Model Info")
    st.write("**Algorithm:** Decision Tree Regressor")
    st.write("**Target:** Concentration of pollutants")
    st.caption("Jadavpur University ChemE")
    st.caption("Made with ❤️ by Abir Acharya")
st.title("AIR POLLUTANT CONCENTRATION MEASUREMENT TOOL")
st.subheader("Enter values for the following parameters to predict the concentration of your chosen pollutant using AI")
with st.expander("How to use the tool"):
    st.write("""
             1. Input Your Data
             2. If any data is unknown, keep it blank
             3. Use prediction button

             """)
from sklearn import tree
# CSS to change placeholder color
st.markdown("""
    <style>
    /* This targets the placeholder text specifically */
    input::placeholder {
        color: #ff4b4b !important; /* Change this Hex code to your preferred color */
        opacity: 1; /* Ensures the color is vibrant and not faded */
    }
    
    /* For Firefox compatibility */
    input::-moz-placeholder {
        color: #ff4b4b !important;
        opacity: 1;
    }
    </style>
    """, unsafe_allow_html=True)
# Increase the font size of all number_input labels
st.markdown("""
    <style>
    /* This targets the label text specifically for number inputs */
    div[data-testid="stNumberInput"] label p {
        font-size: 22px !important;
        font-weight: bold !important;
    }
    </style>
    """, unsafe_allow_html=True)
d = pd.read_excel("AirQualityUCI.xlsx")
DF = pd.DataFrame(d)

# Clean hidden spaces from Excel column names just in case
DF.columns = DF.columns.str.strip()


# 4. Filter and Clean Rows
DF = DF.replace(-200, np.nan).fillna(DF.median(numeric_only=True))
pollu_type=st.radio(":red[Which pollutant do you want to predict:]", [":green[CO(GT)]", ":green[PT08.S1(CO)]", ":green[NMHC(GT)]", ":green[PT08.S2(NMHC)]", ":green[NOx(GT)]", ":green[PT08.S3(NOx)]", ":green[NO2(GT)]", ":green[PT08.S4(NO2)]", ":green[PT08.S5(O3)]"])
if pollu_type==":green[CO(GT)]":
    feature_cols = ["PT08.S1(CO)","NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["CO(GT)"]
elif pollu_type==":green[PT08.S1(CO)]":
    feature_cols = ["CO(GT)","NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["PT08.S1(CO)"]
elif pollu_type==":green[NMHC(GT)]":
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["NMHC(GT)"]
elif pollu_type==":green[PT08.S2(NMHC)]":        
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["PT08.S2(NMHC)"] 
elif pollu_type==":green[NOx(GT)]":
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "PT08.S2(NMHC)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["NOx(GT)"]
elif pollu_type==":green[PT08.S3(NOx)]":                    
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["PT08.S3(NOx)"]
elif pollu_type==":green[NO2(GT)]":     
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["NO2(GT)"]
elif pollu_type==":green[PT08.S4(NO2)]":
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
    y = DF["PT08.S4(NO2)"]
elif pollu_type==":green[PT08.S5(O3)]":
    feature_cols = ["CO(GT)", "PT08.S1(CO)", "NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", "C6H6(GT)",

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "T", "AH", "RH"]
    y = DF["PT08.S5(O3)"]
elif pollu_type==":green[C6H6(GT)]":
     feature_cols = ["CO(GT)", "PT08.S1(CO)","NMHC(GT)", "PT08.S2(NMHC)", "NOx(GT)", 

                "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", 

                "PT08.S5(O3)", "T", "AH", "RH"]
     y = DF["C6H6(GT)"]


import numpy as np

import pandas as pd
# ... (Keep your Imports and Style sections as they are) ...

# 1. Load and Clean Data


# Now this line won't crash
X = DF[feature_cols]


clf = tree.DecisionTreeRegressor()
clf = clf.fit(X, y)

# 2. User Inputs
st.subheader("Input Sensor Data")
col1, col2 = st.columns(2)



if pollu_type==":green[CO(GT)]":
    with col1:

        B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
        C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
        D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
        E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
        F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
        Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
    with col2:
        G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
        H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
        I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
        J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
        L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
        M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[PT08.S1(CO)]":
     with col1:
        A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
        C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
        D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
        E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
        F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
        Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
     with col2:
        G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
        H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
        I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
        J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
        L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
        M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[NMHC(GT)]":
     with col1:
        A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
        B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
        D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
        E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
        F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
        Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
     with col2:
        G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
        H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
        I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
        J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
        L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
        M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[PT08.S2(NMHC)]":
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[NOx(GT)]":
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[PT08.S3(NOx)]":
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[NO2(GT)]":
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1,max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[PT08.S4(NO2)]":
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[PT08.S5(O3)]": 
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            Z= st.number_input(":red[C6H6(GT) in mg/m³ between 0.1 and 75]", value=None, placeholder="Type value here...", min_value=0.1, max_value=75.0)
        with col2:
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)
elif pollu_type==":green[C6H6(GT)]": 
        with col1:
            A = st.number_input(":red[CO(GT) in mg/m between 0 and 100]", value=None, placeholder="Type value here...",min_value=0.0, max_value=100.0)
            B = st.number_input(":red[PT08.S1(CO) between 600 and 2300]", value=None, placeholder="Type value here...",min_value=600.0, max_value=2300.0)
            C = st.number_input(":red[NMHC(GT) in µg/m³ between 5 and 1300]", value=None, placeholder="Type value here...",min_value=5.0, max_value=1300.0)
            D = st.number_input(":red[PT08.S2(NMHC) between 350 and 2500]", value=None, placeholder="Type value here...", min_value=350.0, max_value=2500.0)
            E = st.number_input(":red[NOx(GT) in ppb between 1 and 1700]", value=None, placeholder="Type value here...", min_value=1.0, max_value=1700.0)
            
        with col2:
            F = st.number_input(":red[PT08.S3(NOx) between 300 and 3000]", value=None, placeholder="Type value here...", min_value=300.0, max_value=3000.0)
            G = st.number_input(":red[NO2(GT) µg/m³ between 1 and 400]", value=None, placeholder="Type value here...", min_value=1.0, max_value=400.0)
            H = st.number_input(":red[PT08.S4(NO2) between 500 and 3100]", value=None, placeholder="Type value here...", min_value=500.0, max_value=3100.0,)
            I = st.number_input(":red[PT08.S5(O3) between 200 and 2800]", value=None, placeholder="Type value here...", min_value=200.0, max_value=2800.0)
            J = st.number_input(":red[Temperature (T) in °C (Celsius) between -5 and 50]", value=None, placeholder="Type value here...", min_value=-5.0, max_value=50.0)
            L = st.number_input(":red[AH (Absolute Humidity) % (percentage). between 0.1 and 2.5]", value=None, placeholder="Type value here...", min_value=0.1, max_value=2.5)
            M = st.number_input(":red[RH (Relative Humidity) in g/m³ between 0 and 100]", value=None, placeholder="Type value here...", min_value=0.0, max_value=100.0)








c=100







st.write("If no cell is filled, the app will assume all median values for the missing inputs. Please fill the fields for accurate predictions.")
# 3. Prediction Button
if(c==12):
    st.write("enter something")
else:
    if st.button("Calculate Benzene Concentration"):
         # We pass exactly 12 variables to match the 12 feature_col
         if pollu_type==":green[CO(GT)]":
             input_data = np.array([[B, C, D, E, F, G, H, I, J, L, M, Z]])
         elif pollu_type==":green[PT08.S1(CO)]":
                input_data = np.array([[A, C, D, E, F, G, H, I, J, L, M, Z]])  
         elif pollu_type==":green[NMHC(GT)]":
                input_data = np.array([[A, B, D, E, F, G, H, I, J, L, M, Z]])
         elif pollu_type==":green[PT08.S2(NMHC)]":
                input_data = np.array([[A, B, C, E, F, G, H, I, J, L, M, Z]])
         elif pollu_type==":green[NOx(GT)]":
                input_data = np.array([[A, B, C, D, F, G, H, I, J, L, M, Z]])  
         elif pollu_type==":green[PT08.S3(NOx)]":            
                    input_data = np.array([[A, B, C, D, E, G, H, I, J, L, M, Z]])
         elif pollu_type==":green[NO2(GT)]": 
                    input_data = np.array([[A, B, C, D, E, F, H, I, J, L, M,Z]])
         elif pollu_type==":green[PT08.S4(NO2)]":
                input_data = np.array([[A, B, C, D, E, F, G, I, J, L, M, Z]])
         elif pollu_type==":green[PT08.S5(O3)]":
              input_data = np.array([[A, B, C, D, E, F, G, H, J, L, M, Z]])
         elif pollu_type==":green[C6H6(GT)]":   
              input_data = np.array([[A, B, C, D, E, F, G, H, I, J, L, M]])
              


              
         
              
         
         prediction = clf.predict(input_data)
    
         st.success(f"### Predicted {pollu_type}: {prediction[0]:.2f} mg/m³")  


plt.show()
st.write("""WHY USE THIS APP?
IN TRADITIONAL ENGINEERING AND DATA ANALYSIS, CALCULATING OUTCOMES MANUALLY FROM COMPLEX DATASETS IS TIME-CONSUMING AND PRONE TO HUMAN ERROR. THIS APPLICATION LEVERAGES MACHINE LEARNING AND REGRESSION TO PROVIDE INSTANT, DATA-DRIVEN PREDICTIONS. INSTEAD OF SEARCHING THROUGH MANUAL TABLES OR PERFORMING COMPLEX CALCULUS, YOU CAN GET AN ESTIMATE IN SECONDS.

THE NEED FOR PREDICTIVE ANALYTICS
EFFICIENCY: REDUCE THE TIME SPENT ON REPETITIVE MANUAL CALCULATIONS.

ACCURACY: MINIMIZE HUMAN ERRORS BY USING A MODEL TRAINED ON VERIFIED HISTORICAL DATA.

INSIGHT: UNDERSTAND HOW DIFFERENT INPUT VARIABLES LIKE TEMPERATURE OR PRESSURE IMPACT YOUR FINAL TARGET RESULT.

🛠️ HOW TO USE THE PREDICTOR
TO GET THE MOST ACCURATE RESULTS, PLEASE FOLLOW THESE STEPS:

ENTER EVERY VALUE: FILL IN ALL THE INPUT FIELDS IN THE SIDEBAR OR MAIN PANEL. THE MODEL REQUIRES A COMPLETE SET OF DATA TO FUNCTION; LEAVING A FIELD BLANK WILL RESULT IN AN ERROR.

VERIFY UNITS: ENSURE YOUR INPUTS MATCH THE REQUIRED UNITS LIKE CELSIUS, BAR, OR KG/MOL AS SPECIFIED NEXT TO THE INPUT BOXES.

CLICK PREDICT: ONCE YOUR DATA IS ENTERED, PRESS THE PREDICT BUTTON. THE SYSTEM WILL PROCESS YOUR INPUTS THROUGH THE TRAINED SCIKIT-LEARN MODEL.

INTERPRET RESULTS: YOUR PREDICTION WILL APPEAR HIGHLIGHTED BELOW. REMEMBER, THIS IS A STATISTICAL ESTIMATE BASED ON THE TRENDS FOUND IN YOUR TRAINING DATA.

⚠️ IMPORTANT NOTE
DATA INTEGRITY: THIS TOOL IS DESIGNED FOR EDUCATIONAL AND PRELIMINARY ANALYTICAL PURPOSES. FOR CRITICAL CHEMICAL ENGINEERING PROCESSES, ALWAYS CROSS-VERIFY MODEL OUTPUTS WITH STANDARD LABORATORY PROCEDURES AND PHYSICAL PROPERTY TABLES.

""")
