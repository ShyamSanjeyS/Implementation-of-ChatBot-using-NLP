
# 🤖 Chatbot NLP Assistant

<img src="https://img.shields.io/badge/python-3.9+-blue.svg?style=flat-square" alt="Python"/>  <img src="https://img.shields.io/badge/Streamlit-Enabled-red.svg?style=flat-square"/>  <img src="https://img.shields.io/badge/nltk-enabled-green?style=flat-square" alt="nltk"/>  <img src="https://img.shields.io/badge/scikit--learn-ML-yellow.svg?style=flat-square"/>

A smart and modular conversational AI assistant, built with **Python**, classic NLP and machine learning (scikit-learn), and hosted via a modern **Streamlit** web interface. Perfect for natural dialogue, intent recognition, and easily customizable conversation logic.

***

##  Features

- **Intent Recognition \& Contextual Responses** using machine learning.
- **Easily Extensible:** Change `intents.json` to add or edit chatbot knowledge—zero code changes needed.
- **Interactive Streamlit Web UI** for live conversations.
- **ML Pipeline:** Trainable with scikit-learn (no deep learning required).
- **Chat Logging:** Persist conversations for later analytics.
- **Modular Codebase** for easy updates.

***

## 📦 Tech Stack

| Category | Tools Used |
| :-- | :-- |
| **Language** | Python 3.9+ |
| **NLP** | NLTK |
| **ML Model** | scikit-learn (Logistic Regression, TF-IDF) |
| **UI** | Streamlit |
| **Other** | pickle, csv, json |


***

## 📁 Project Structure

_Directory Overview:_

```
.
├── .streamlit/              # Streamlit configuration
├── Basicbot.py              # Baseline chatbot script
├── ChatBot.py               # Original Streamlit UI script
├── chat_log.csv             # Exported chat logs
├── chatbot_model.pkl        # Trained ML model
├── ChatUI.png               # UI screenshot (see below)
├── FinalBot.py              # Main Streamlit app (ML-based)
├── intents.json             # All chatbot intents and sample inputs/responses
├── labels.pkl               # Label encoder for model
├── README.md                # You are here!
├── requirements.txt         # Dependency list
├── train.py                 # Model training script
├── vectorizer.pkl           # TF-IDF vectorizer
└── ... (other helper files)
```


***

##  Screenshots

Main Chatbot UI – user conversation in action:

Classic Chat UI 
![chat](chatbot.png) 
Enhanced Chatbot Assistant View 
![bot](chatUI.png)



---

## 💻 Quickstart

Get your own chatbot instance up and running in minutes!

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/ShyamSanjeyS/Implementation-of-ChatBot-using-NLP.git
cd Implementation-of-ChatBot-using-NLP
```


### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

If you’re running for the first time, ensure NLTK resources are downloaded:

```python
import nltk; nltk.download('punkt')
```


### 3️⃣ Train the Model

```bash
python train.py
```

- This creates `chatbot_model.pkl`, `vectorizer.pkl`, and `labels.pkl`.


### 4️⃣ Start the Web Chatbot (Streamlit)

```bash
streamlit run FinalBot.py
```

Open the browser at [http://localhost:8501/](http://localhost:8501/) and start chatting!

***

##  How it Works

1. **Define Intents:** All conversation logic (patterns + responses) in `intents.json`.
2. **Train:** Preprocess inputs, vectorize using TF-IDF, and train Logistic Regression on intent tags.
3. **Chat:** User messages go to the model; most likely intent triggers a contextual response.

***

## 🛠️ Customizing

**To add new topics or responses:**

- Edit `intents.json` (add your own patterns/responds).
- Retrain with `python train.py`.

***

##  Contact

**Author:** ShyamSanjey
🔗 [LinkedIn](https://www.linkedin.com/in/shyamsanjey2004)
🔗 [GitHub](https://github.com/ShyamSanjeyS)
✉️ shyamsanjey.s@gmail.com

For feature requests or suggestions, please open an issue or message the author directly.

***

## 📜 License
[LICENSE](LICENSE)
MIT License – for learning, research, and demo use.

***

*Chat intelligently. Expand easily. Built for learning and rapid prototyping!*

***



<div style="text-align: center">⁂</div>

[^1]: chatbot.jpg

[^2]: chatUI.jpg

[^3]: Readme.md

[^4]: image.jpg

