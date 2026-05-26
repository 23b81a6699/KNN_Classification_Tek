import streamlit as st
import numpy as np
import pickle

# ------------------------------------------------
# Page Config
# ------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model
# ------------------------------------------------
model = pickle.load(open("models/KNN_Classifier.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>🚢 Titanic Survival Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict whether a passenger survived or not using KNN Classification 🚀
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar Hyperparameters
# ------------------------------------------------
st.sidebar.header("⚙️ KNN Hyperparameters")

n_neighbors = st.sidebar.slider("Neighbors", 1, 20, 5)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

metric = st.sidebar.selectbox(
    "Metric",
    ["minkowski", "euclidean", "manhattan"]
)

st.sidebar.success("Model Ready ✅")

# ------------------------------------------------
# User Inputs
# ------------------------------------------------
st.subheader("🧾 Enter Passenger Details")

col1, col2, col3 = st.columns(3)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=25
    )

with col2:
    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    sibsp = st.number_input(
        "Siblings / Spouses",
        min_value=0,
        max_value=10,
        value=0
    )

with col3:
    parch = st.number_input(
        "Parents / Children",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Fare",
        min_value=0.0,
        value=50.0
    )

# ------------------------------------------------
# Encoding
# ------------------------------------------------
sex = 1 if sex == "Male" else 0

# ------------------------------------------------
# Prediction
# ------------------------------------------------
if st.button("🎯 Predict Survival"):

    input_data = np.array([
        [pclass, sex, age, sibsp, parch, fare]
    ])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    if prediction[0] == 1:
        result = "✅ Survived"
    else:
        result = "❌ Not Survived"

    st.markdown(
        f"""
        <div class='prediction-box'>
        Prediction Result:
        <br><br>
        <span>{result}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------
# Footer
# ------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4>✨ Built using Streamlit & Scikit-Learn ✨</h4>
    </center>
    """,
    unsafe_allow_html=True
)