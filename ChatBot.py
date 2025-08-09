import os
import json
import datetime
import csv
import nltk
import ssl
import streamlit as st
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Setup
ssl._create_default_https_context = ssl._create_unverified_context
nltk.data.path.append(os.path.abspath("nltk_data"))
nltk.download('punkt')

# Load intents
with open("intents.json", "r") as file:
    intents = json.load(file)

# Train model
vectorizer = TfidfVectorizer(ngram_range=(1, 4))
clf = LogisticRegression(random_state=0, max_iter=10000)

tags, patterns = [], []
for intent in intents:
    for pattern in intent['patterns']:
        tags.append(intent['tag'])
        patterns.append(pattern)

x = vectorizer.fit_transform(patterns)
y = tags
clf.fit(x, y)

# Chatbot response function
def chatbot(input_text):
    input_text = vectorizer.transform([input_text])
    tag = clf.predict(input_text)[0]
    for intent in intents:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

# Streamlit app
counter = 0

def main():
    global counter
    st.set_page_config(page_title="NLP Chatbot", layout="centered")
    st.markdown("<h1 style='text-align: center;'>🤖 AI Chatbot Assistant</h1>", unsafe_allow_html=True)

    menu = ["Home", "Conversation History", "About"]
    choice = st.sidebar.selectbox("📂 Menu", menu)

    if choice == "Home":
        st.write("💬 Start chatting below")

        # Ensure CSV file exists
        if not os.path.exists('chat_log.csv'):
            with open('chat_log.csv', 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(['User Input', 'Chatbot Response', 'Timestamp'])

        counter += 1
        user_input = st.chat_input("Type your message")

        if user_input:
            response = chatbot(user_input)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # User bubble
            st.markdown(f"""
                <div style="background-color:#1e88e5; color:white; padding: 12px 18px; border-radius: 12px;
                            margin: 10px 0 5px auto; width: fit-content; max-width: 80%; text-align: right;">
                    <b>You:</b> {user_input}
                </div>
            """, unsafe_allow_html=True)

            # Bot bubble
            st.markdown(f"""
                <div style="background-color:#2c2f33; color:#ffffff; padding: 12px 18px; border-radius: 12px;
                            margin: 5px auto 15px 0; width: fit-content; max-width: 80%; text-align: left;">
                    <b>Bot:</b> {response}
                </div>
            """, unsafe_allow_html=True)

            # Save to CSV
            with open('chat_log.csv', 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([user_input, response, timestamp])

            if response.lower() in ['goodbye', 'bye']:
                st.success("👋 Thank you for chatting. Have a great day!")
                st.stop()

    elif choice == "Conversation History":
        st.subheader("🕒 Previous Conversations")
        if os.path.exists('chat_log.csv'):
            with open('chat_log.csv', 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    st.markdown(f"""
                        <div style="padding:10px; border-bottom:1px solid #444;">
                            <b>User:</b> {row[0]}<br>
                            <b>Bot:</b> {row[1]}<br>
                            <small style='color:gray'>🕒 {row[2]}</small>
                        </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No chat history found.")

    elif choice == "About":
        st.subheader(" About the Project")
        st.markdown("""
        This chatbot uses **Natural Language Processing (NLP)** and **Logistic Regression** to predict the intent of a user's message and generate a relevant response.

        ###  How it works:
        - Uses `TfidfVectorizer` to extract features from training phrases
        - Classifies intent using `LogisticRegression`
        - Responds using randomly selected replies from `intents.json`
        - Built with the **Streamlit** web framework for interactivity

        ###  Dataset
        The chatbot is trained on a set of labeled **intents** like `greeting`, `about`, `budget`, etc.

        ###  Features
        - Live chat interface
        - Custom chat bubble design
        - Chat history viewer
        - Compatible with **light and dark themes**

        ###  Conclusion
        This project is a good starting point for AI assistants. You can extend it using:
        - Deep learning models
        - Pre-trained transformers (like BERT)
        - Real-time APIs (weather, finance, etc.)
        """)

if __name__ == '__main__':
    main()
