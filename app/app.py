import streamlit as st
import joblib

# Load model & scaler
model = joblib.load("models/knn_model.pkl")
scaler = joblib.load("models/scaler.pkl")

labels = {
    0: "🌸 Iris Setosa",
    1: "🌿 Iris Versicolor",
    2: "🌼 Iris Virginica"
}

st.set_page_config(page_title="Iris Predictor", layout="centered")

# 🎨 CLEAN STYLE
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    max-width: 700px;
    margin: auto;
}

h1 {
    text-align: center;
    font-weight: 700;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #ff4b4b, #ff7b7b);
    color: white;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
    border: none;
}

.stSlider {
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

# 🌸 TITLE
st.markdown("<h1>🌸 Iris Flower Prediction</h1>", unsafe_allow_html=True)

st.write("### Enter flower measurements")

# 🎛️ SLIDERS (STACKED = cleaner alignment)
sl = st.slider("Sepal Length", 4.0, 8.0)
sw = st.slider("Sepal Width", 2.0, 4.5)
pl = st.slider("Petal Length", 1.0, 7.0)
pw = st.slider("Petal Width", 0.1, 2.5)

# SESSION STATE
if "prediction" not in st.session_state:
    st.session_state.prediction = None

# BUTTON
if st.button("🔍 Predict"):
    input_data = [[sl, sw, pl, pw]]
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    st.session_state.prediction = prediction

# RESULT (CENTERED CARD)
if st.session_state.prediction is not None:
    result = labels[st.session_state.prediction]

    st.markdown(f"""
    <div style="
        margin-top:20px;
        padding:15px;
        border-radius:10px;
        text-align:center;
        font-size:18px;
        font-weight:600;
        background: #e6f4ea;
        border: 1px solid #b7e1cd;
    ">
        Prediction: {result}
    </div>
    """, unsafe_allow_html=True)