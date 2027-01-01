import re
import string
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

# Ensure stopwords are available (helpful when deploying to Streamlit Cloud)
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩")
st.title("📩 SMS Spam Classifier")
st.write("Paste any text message below to check if it looks like **spam** or a **normal (ham)** message.")

user_msg = st.text_area("Message:", height=120, placeholder="e.g., URGENT! You have won a FREE £1000 prize...")

if st.button("Check Message", type="primary"):
    if not user_msg.strip():
        st.warning("Please enter a message first!")
    else:
        cleaned = clean_text(user_msg)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        probs = model.predict_proba(vec)[0]
        confidence = probs[prediction] * 100

        if prediction == 1:
            st.error(f"🚨 **Likely SPAM!** (Confidence: {confidence:.1f}%)")
        else:
            st.success(f"✅ **Looks safe (Ham)** (Confidence: {confidence:.1f}%)")