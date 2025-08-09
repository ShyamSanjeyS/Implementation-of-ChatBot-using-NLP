import os
import pickle
import datetime
import csv
import streamlit as st
import nltk
import random
import json

# Load ML components
model = pickle.load(open("chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
labels = pickle.load(open("labels.pkl", "rb"))

# Load intents
with open("intents.json", "r", encoding="utf-8") as file:
    intents = json.load(file)

# Fallback responses
FALLBACK_RESPONSES = [
    "I'm not sure I understand. Could you rephrase that?",
    "Sorry, I don't have an answer for that right now.",
    "Let me get back to you on that. Can you try asking differently?"
]

# Chatbot logic
def chatbot_response(text):
    try:
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        tag = labels[prediction]
        for intent in intents:
            if intent["tag"] == tag:
                return random.choice(intent["responses"])
    except:
        pass
    return random.choice(FALLBACK_RESPONSES)

# Page setup
st.set_page_config(page_title="Chatbot Assistant", layout="centered")

# Header + Logo (Your provided image)
st.markdown("""
    <div style="text-align:center; padding-bottom: 10px;">
        <img src="https://www.shutterstock.com/image-vector/chat-bot-icon-design-robot-600nw-2476207303.jpg" alt="logo" width="80" style="border-radius:10px;">
        <h2 style="margin-bottom: 5px;">Chatbot Assistant</h2>
        <p style="font-size: 15px; color: gray;">A simple and smart conversational assistant</p>
    </div>
    <hr style="margin-top: 0;">
""", unsafe_allow_html=True)

# Sidebar navigation
menu = ["Chat", "History", "About"]
choice = st.sidebar.selectbox("Navigation", menu)

# Chat Interface
if choice == "Chat":
    st.write("Start a conversation below:")

    if not os.path.exists('chat_log.csv'):
        with open('chat_log.csv', 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['User Input', 'Chatbot Response', 'Timestamp'])

    user_input = st.chat_input("Type your message")

    if user_input and user_input.strip():
        response = chatbot_response(user_input)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Display user message
        st.markdown(f"""
            <div style="background-color:#007acc; color:white; padding:12px 18px; border-radius:12px;
                        margin: 10px 0 5px auto; width: fit-content; max-width: 80%; text-align: right;">
                {user_input}
            </div>
        """, unsafe_allow_html=True)

        # Display bot response
        st.markdown(f"""
            <div style="background-color:#e3e3e3; color:#111; padding:12px 18px; border-radius:12px;
                        margin: 5px auto 15px 0; width: fit-content; max-width: 80%; text-align: left;">
                {response}
            </div>
        """, unsafe_allow_html=True)

        # Save to log
        with open('chat_log.csv', 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([user_input, response, timestamp])

    elif user_input == "":
        st.warning("Input cannot be empty.")

# History view
elif choice == "History":
    st.subheader("Conversation History")
    if os.path.exists('chat_log.csv'):
        with open('chat_log.csv', 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                st.markdown(f"""
                    <div style="background-color:#2a2a2a; color:#eeeeee; padding:12px; border-radius:8px; margin-bottom:10px;">
                        <b>User:</b> {row[0]}<br>
                        <b>Bot:</b> {row[1]}<br>
                        <span style='color:#bbbbbb; font-size: 12px;'>Timestamp: {row[2]}</span>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.info("No chat history found.")

# About section
elif choice == "About":
    st.subheader("About this Application")
    st.write("""
        This chatbot is powered by a machine learning model that classifies user input into predefined intents using TF-IDF and Logistic Regression.
    """)
    st.markdown("""
        **Features:**
        - Fast, accurate intent classification
        - Clean and professional UI
        - Fallback handling
        - Persistent chat logging

        **Tech Stack:**
        - Python
        - NLTK
        - Scikit-learn
        - Streamlit
    """)
