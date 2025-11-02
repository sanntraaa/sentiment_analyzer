import streamlit as st
from textblob import TextBlob
from transformers import pipeline
import matplotlib.pyplot as plt

st.title("🧠 AI Sentiment Analyzer")
st.write("Enter text below to analyze sentiment.")

# --- Sidebar ---
st.sidebar.subheader("⚙️ Model Settings")
use_transformer = st.sidebar.checkbox("Use Hugging Face Model")
if use_transformer:
    st.sidebar.write("Model: DistilBERT sentiment pipeline")

st.sidebar.subheader("📊 Visualization Options")
show_chart = st.sidebar.checkbox("Show Polarity Chart (with TextBlob)")

# --- Main Page ---
user_input = st.text_area("Your Text", "")

# --- Button 1: TextBlob Analysis ---
if st.button("Analyze Sentiment (TextBlob)"):
    if user_input.strip():
        blob = TextBlob(user_input)
        sentiment = blob.sentiment
        st.subheader("🔍 Sentiment Analysis Result (TextBlob)")
        st.write(f"**Polarity:** {sentiment.polarity:.2f}")
        st.write(f"**Subjectivity:** {sentiment.subjectivity:.2f}")

        if sentiment.polarity > 0:
            st.success("Positive 😊")
        elif sentiment.polarity < 0:
            st.error("Negative 😞")
        else:
            st.info("Neutral 😐")

        st.subheader("Sentence-wise Breakdown:")
        for sentence in blob.sentences:
            st.write(f"- {sentence} → {sentence.sentiment.polarity:.2f}")
        
        # Visualization logic (corrected to be inside the button press)
        if show_chart:
            st.subheader("Polarity Chart")
            polarities = [s.sentiment.polarity for s in blob.sentences]
            fig, ax = plt.subplots()
            ax.bar(range(len(polarities)), polarities)
            ax.set_title("Sentence Polarity Chart")
            st.pyplot(fig)
    else:
        st.warning("Please enter some text!")

# --- Button 2: Transformer Analysis ---
if use_transformer:
    if st.button("Analyze with Transformer"):
        if user_input.strip():
            st.subheader("🔍 Sentiment Analysis Result (Transformer)")
            # Load model on demand to save resources
            model = pipeline("sentiment-analysis")
            result = model(user_input)[0]
            st.write(f"**Label:** {result['label']} ({result['score']:.2f})")
        else:
            st.warning("Please enter some text!")
