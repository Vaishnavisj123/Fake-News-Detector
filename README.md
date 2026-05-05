📰 Fake News Detection using Machine Learning
📌 Overview

This project is a basic AI-based web application that classifies news articles as REAL or FAKE using Natural Language Processing (NLP) and Machine Learning techniques.

The system is built using TF-IDF vectorization and a Naive Bayes classifier, and deployed with a simple and interactive Streamlit UI.

🎯 Objective

To develop a machine learning model that can:

Analyze textual news data
Classify it as real or fake
Provide prediction with confidence score
🧠 Technologies Used
Python
Pandas & NumPy – Data handling
Scikit-learn – Machine Learning
TF-IDF Vectorizer – Text feature extraction
Naive Bayes Algorithm – Classification
Streamlit – Web interface

📂 Project Structure
Fake-News-Detection/
│
├── app.py               # Streamlit UI
├── model.pkl           # Trained ML model
├── vectorizer.pkl      # TF-IDF vectorizer
├── Fake.csv            # Fake news dataset
├── True.csv            # Real news dataset
├── notebook.ipynb      # Model training code
└── README.md           # Project documentation

⚙️ How It Works
Load dataset (Fake + Real news)
Preprocess text (lowercase, cleaning)
Convert text into numerical features using TF-IDF
Train model using Naive Bayes
Predict whether input news is REAL or FAKE
Display result using Streamlit UI

🚀 How to Run the Project
Step 1: Install Dependencies
pip install pandas numpy scikit-learn streamlit
Step 2: Run Application
python -m streamlit run app.py
Step 3: Open in Browser
http://localhost:8501

📊 Features
User-friendly interface
Real-time prediction
Confidence score display
Sample news testing option
Color-coded results (Real / Fake)
