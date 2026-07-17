import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# -----------------------------
# Load Model & Encoders
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))

car_encoder = pickle.load(open("car_encoder.pkl", "rb"))
fuel_encoder = pickle.load(open("fuel_encoder.pkl", "rb"))
selling_encoder = pickle.load(open("selling_encoder.pkl", "rb"))
transmission_encoder = pickle.load(open("transmission_encoder.pkl", "rb"))

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b,#111827);
}

.main-title{
    text-align:center;
    color:white;
    font-size:42px;
    font-weight:bold;
}

.sub-title{
    text-align:center;
    color:#cbd5e1;
    font-size:18px;
}

.prediction-card{
    background:#16a34a;
    color:white;
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:30px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("<h1 class='main-title'>🚗 AI Car Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Predict Used Car Selling Price using Machine Learning</p>", unsafe_allow_html=True)

st.divider()

# -----------------------------
# Layout
# -----------------------------
left, right = st.columns(2)

with left:

    car_name = st.selectbox(
        "🚗 Car Name",
        car_encoder.classes_
    )

    year = st.number_input(
        "📅 Manufacturing Year",
        min_value=2000,
        max_value=2030,
        value=2018
    )

    present_price = st.number_input(
        "💰 Present Price (Lakhs)",
        min_value=0.0,
        value=5.0
    )

    driven_kms = st.number_input(
        "🛣️ Driven Kilometers",
        min_value=0,
        value=25000
    )

with right:

    fuel = st.selectbox(
        "⛽ Fuel Type",
        fuel_encoder.classes_
    )

    selling = st.selectbox(
        "🏢 Selling Type",
        selling_encoder.classes_
    )

    transmission = st.selectbox(
        "⚙️ Transmission",
        transmission_encoder.classes_
    )

    owner = st.selectbox(
        "👤 Previous Owners",
        [0,1,2,3]
    )

st.divider()

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Selling Price", use_container_width=True):

    car_encoded = car_encoder.transform([car_name])[0]
    fuel_encoded = fuel_encoder.transform([fuel])[0]
    selling_encoded = selling_encoder.transform([selling])[0]
    transmission_encoded = transmission_encoder.transform([transmission])[0]

    input_data = pd.DataFrame([[

        car_encoded,
        year,
        present_price,
        driven_kms,
        fuel_encoded,
        selling_encoded,
        transmission_encoded,
        owner

    ]], columns=[

        "Car_Name",
        "Year",
        "Present_Price",
        "Driven_kms",
        "Fuel_Type",
        "Selling_type",
        "Transmission",
        "Owner"

    ])

    prediction = model.predict(input_data)[0]

    st.markdown(
        f"""
        <div class="prediction-card">
        💰 Estimated Selling Price<br><br>
        ₹ {prediction:.2f} Lakhs
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()

st.caption("Developed using Python • Scikit-Learn • Streamlit")