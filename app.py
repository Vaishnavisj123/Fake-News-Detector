import streamlit as st
import pickle

# --- Load Model ---
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# --- Page Config ---
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# --- Custom CSS ---
st.markdown("""
    <style>
    body {
        background-color: #f5f7fa;
    }
    .title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: #2c3e50;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #7f8c8d;
        margin-bottom: 25px;
    }
    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("📌 About Project")
st.sidebar.write("""
This AI model classifies news as **REAL or FAKE**  
using:
- TF-IDF Vectorization  
- Naive Bayes Algorithm  

""")

st.sidebar.markdown("---")
st.sidebar.write("👩‍💻 Developed by: Viashnavi Jadhav")

# --- Title Section ---
st.markdown('<div class="title">📰 Fake News Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyze news authenticity using Machine Learning</div>', unsafe_allow_html=True)

# --- Input Section ---
st.write("### ✍️ Enter News Content")
input_text = st.text_area("", height=200, placeholder="Paste news article here...")

# --- Sample Button ---
if st.button("📄 Try Sample News"):
    input_text = "The government has announced a new policy to improve education system across the country."

# --- Predict Button ---
if st.button("🔍 Analyze News"):

    if input_text.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        vec = vectorizer.transform([input_text])
        prediction = model.predict(vec)[0]
        prob = model.predict_proba(vec).max()

        # --- Result Output ---
        if prediction == 1:
            st.markdown(f"""
                <div class="result-box" style="background-color:#d4edda; color:#155724;">
                ✅ REAL NEWS <br>
                Confidence: {prob*100:.2f}%
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-box" style="background-color:#f8d7da; color:#721c24;">
                ❌ FAKE NEWS <br>
                Confidence: {prob*100:.2f}%
                </div>
            """, unsafe_allow_html=True)

# --- Footer ---
st.markdown("---")
st.markdown("💡 Built using Machine Learning (TF-IDF + Naive Bayes)")