import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)


@st.cache_resource
def load_models():
    logistic = joblib.load(
        "model_training/logistic_regression.pkl"
    )

    random_forest = joblib.load(
        "model_training/random_forest.pkl"
    )

    return logistic, random_forest


logistic_model, random_forest_model = load_models()


st.title("Heart Disease Predictor")
st.write("Predict heart disease risk using machine learning.")


model_name = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Random Forest"]
)


st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=50
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [1, 2, 3, 4]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        min_value=50,
        max_value=700,
        value=200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0, 1]
    )

    restecg = st.selectbox(
        "Resting ECG",
        [0, 1, 2]
    )

with col2:
    thalach = st.number_input(
        "Maximum Heart Rate",
        min_value=50,
        max_value=250,
        value=150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1]
    )

    oldpeak = st.number_input(
        "ST Depression",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope",
        [1, 2, 3]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thalassemia",
        [3, 6, 7]
    )


sex_value = 1 if sex == "Male" else 0


input_data = pd.DataFrame([{
    "age": age,
    "sex": sex_value,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
}])


if st.button("Predict", use_container_width=True):

    if model_name == "Logistic Regression":
        model = logistic_model
    else:
        model = random_forest_model

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    if prediction == 1:
        st.error("Prediction: Heart Disease Detected")
    else:
        st.success("Prediction: No Heart Disease Detected")

    st.metric(
        "Predicted Probability",
        f"{probability * 100:.2f}%"
    )

    st.caption(
        f"Model used: {model_name}"
    )
