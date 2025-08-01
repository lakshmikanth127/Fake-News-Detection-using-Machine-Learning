import pandas as pd
import re
import string
import joblib
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return " ".join([w for w in text.split() if w not in stop_words])

def train_model():
    df = pd.read_csv('data/fake_or_real_news.csv')
    df['text'] = df['text'].astype(str).apply(clean_text)
    df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})

    X_train, _, y_train, _ = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)

    model = LogisticRegression()
    model.fit(X_train_vec, y_train)

    joblib.dump(model, 'backend/model/model.pkl')
    joblib.dump(vectorizer, 'backend/model/vectorizer.pkl')

if __name__ == "__main__":
    train_model()
