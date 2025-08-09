import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle
import numpy as np
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Initialize
lemmatizer = WordNetLemmatizer()
nltk.download('punkt')
nltk.download('wordnet')

# Load intents (your file is a list directly)
with open('intents.json', 'r', encoding='utf-8') as file:
    intents = json.load(file)

# Data preprocessing
corpus = []
tags = []
for intent in intents:
    tag = intent['tag']
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern)
        tokens = [lemmatizer.lemmatize(word.lower()) for word in tokens if word.isalnum()]
        sentence = " ".join(tokens)
        corpus.append(sentence)
        tags.append(tag)

# Encode tags
labels = sorted(list(set(tags)))
label_map = {label: idx for idx, label in enumerate(labels)}
y = np.array([label_map[tag] for tag in tags])

# Feature extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

# Train model
model = LogisticRegression(max_iter=10000)
model.fit(X, y)

# Save model and objects
with open("chatbot_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("labels.pkl", "wb") as f:
    pickle.dump(labels, f)

print("✅ Chatbot model trained and saved (without TensorFlow).")
