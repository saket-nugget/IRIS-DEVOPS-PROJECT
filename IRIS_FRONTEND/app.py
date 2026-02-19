import streamlit as st
import requests

BACKEND_URL = "https://saket-iris-project.jollyrock-35a2545c.centralindia.azurecontainerapps.io/predict"

st.set_page_config(page_title = "Iris Predictor",page_icon="🌸")
st.title("🌸 IRIS FLOWER PREDICTOR")
st.write("Adjust the sliders below to classify the Iris flower:")

sepal_length = st.slider("Sepal Length",4.0,8.0,5.1)
sepal_width = st.slider("Sepal Width",2.0,5.0,3.5)
petal_length = st.slider("Petal Length",1.0,7.0,1.4)
petal_width = st.slider("Petal Width",0.1,3.0,0.2)

if st.button("Predict"):
    payload = {
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width
    }
    with st.spinner("Asking Azure UI..."):
        try:
            response = requests.post(BACKEND_URL,json=payload)
            response.raise_for_status()
            result = response.json()
            st.success(f"The model predicted that this is an **{result['prediction'].capitalize()}**!")
        except Exception as e:
            st.error(f"Failed to connect to Backend. Error: {e}")