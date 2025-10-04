# use this command in tyerminal "streamlit run streamlit_app.py"
import streamlit as st
import requests
from scripts import s3

# Defimne API end point 
API_URL = 'http://127.0.0.1:8000/api/v1/'

headers = {
    'Content-Type' : 'application/json'
}

st.title("ML Model Serving Over REST API")

model = st.selectbox("Select Model", ["Sentiment Classifier", "Disaster Clasifier"])

if model == "Sentiment Classifier":
    text = st.text_area("enter your movie review")
    user_id = st.text_input("enter user id", "karan@gmail.com")
    
    data = {"text": [text], "user_id": user_id}
    model_api = "sentiment_analysis"

if model == "Disaster Clasifier":
    text = st.text_area("enter your movie review")
    user_id = st.text_input("enter user id", "karan@gmail.com")
    
    data = {"text": [text], "user_id": user_id}
    model_api = "disaster_classifier"    
    
 
if st.button("Predict"):
    with st.spinner("Predicting.. Please wait!!!"):
        response = requests.post(API_URL+model_api, headers = headers, json = data)
        
        output = response.json()
    
    st.write(output)