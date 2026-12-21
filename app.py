import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("amazon_sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="Amazon Sentiment Analysis",
    page_icon="🛒",
    layout="centered"
)

st.title("🛒 Amazon Product Review Sentiment Analysis")
st.write("Enter a product review to predict its sentiment.")

# User input
review = st.text_area("Enter your Amazon review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        review_vector = vectorizer.transform([review])
        prediction = model.predict(review_vector)[0]

        if prediction == "Positive":
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")
    else:
        st.warning("Please enter a review.")