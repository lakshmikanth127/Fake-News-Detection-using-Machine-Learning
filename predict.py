import joblib
import re
import string
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

model = joblib.load('backend/model/model.pkl')
vectorizer = joblib.load('backend/model/vectorizer.pkl')

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return " ".join([w for w in text.split() if w not in stop_words])

def predict_label(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    return int(model.predict(vec)[0])
