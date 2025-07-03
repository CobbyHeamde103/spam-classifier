import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📧 Spam Classifier")
st.write("Enter a message to check if it's spam or not.")

user_input = st.text_area("Message:")

if st.button("Predict"):
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)[0]
    result = "🚫 Spam" if prediction == 1 else "✅ Not Spam"
    st.subheader(f"Prediction: {result}")
