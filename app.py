import streamlit as st #për nderfaqen interaktive,
import pandas as pd #per manipulim te dhenave
import numpy as np
import joblib # per ngarkimin e modelitt te trajnuar
from sklearn.metrics import mean_absolute_error, r2_score #për të vlerësuar performancën e modelit.

#  Konfigurimi i aplikacionit
st.set_page_config(page_title="E-Commerce Price Predictor", layout="centered")

st.title("🛒 E-Commerce Price Predictor")
st.sidebar.header("📥 Vendos të dhënat:")

#Ngarkimi i modelit të trajnuar
try:
    model = joblib.load("best_model.pkl")
except Exception as e:
    st.error(f"❌ Problem gjatë ngarkimit të modelit: {e}")
    st.stop()

# Ngarkimi dhe përgatitja e datasetit
try:
    df = pd.read_csv("ecommerce_dataset_updated.csv")
    df = df.dropna()
    df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'], dayfirst=True)  # Shto konvertimin e dates
    df['Purchase_Day'] = df['Purchase_Date'].dt.day                         # Shto Purchase_Day
    df['Purchase_Month'] = df['Purchase_Date'].dt.month                     # Tashmë ekziston
    df['Purchase_Year'] = df['Purchase_Date'].dt.year                       # Shto Purchase_Year
    df = df.drop(columns=['User_ID', 'Product_ID', 'Purchase_Date'])
except Exception as e:
    st.error(f"❌ Problem gjatë ngarkimit të datasetit: {e}")
    st.stop()

#Përcaktimi i veçorive hyrëse
feature_names = ['Category', 'Payment_Method', 'Price (Rs.)', 'Discount (%)', 'Purchase_Day', 'Purchase_Month', 'Purchase_Year']

#Marrja e inputeve nga përdoruesi
def get_user_input():
    input_data = {}
    for col in feature_names:
        if df[col].dtype in ['int64', 'float64']:
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            mean_val = float(df[col].mean())
            if min_val == max_val:
                min_val -= 1
                max_val += 1
            input_data[col] = st.sidebar.number_input(col, min_val, max_val, mean_val)
        else:
            options = sorted(df[col].dropna().unique())
            input_data[col] = st.sidebar.selectbox(col, options)
    return pd.DataFrame([input_data])

user_input = get_user_input()

# Verifikimi i inputit
missing_cols = [col for col in feature_names if col not in user_input.columns]
if missing_cols:
    st.error(f"❌ Mungojnë kolonat në input: {missing_cols}")
    st.stop()

user_input = user_input[feature_names]

# Paraqitja e inputeve
st.subheader("📄 Të dhënat që dhatë:")
st.write(user_input)

# Parashikimi i çmimit final
try:
    prediction = model.predict(user_input)[0]
    st.subheader("📊 Parashikimi:")
    st.success(f"💸 Çmimi Final i Parashikuar: ₹{prediction:.2f}")
except Exception as e:
    st.error(f"❌ Problem gjatë parashikimit: {e}")

st.subheader("📉 Performance e Modelit:")

#Vlerësimi i performancës së modelit
X_all = df[feature_names]
y_true = df['Final_Price(Rs.)']
try:
    y_pred = model.predict(X_all)
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"{mean_absolute_error(y_true, y_pred):.2f}") #MAE-Gabimi mesatar absolut
    col2.metric("RMSE", f"{np.sqrt(((y_true - y_pred)**2).mean()):.2f}") #RMSE-Rrënja katrore e gabimit mesatar
    col3.metric("R²", f"{r2_score(y_true, y_pred):.4f}")#R²-Koeficienti i përshtatjes (si pershtatet modeli)
except Exception as e:
    st.error(f"❌ Problem gjatë llogaritjes së performancës: {e}")

#Analiza e korrelacionit
st.subheader("📌 Korrelacioni i kolonave numerike:")
st.dataframe(df.select_dtypes(include=[np.number]).corr().round(2))
