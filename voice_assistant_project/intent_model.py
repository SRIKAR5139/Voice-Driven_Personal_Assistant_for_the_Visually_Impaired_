# intent_model.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

def train_intent_model():
    commands = [
        "what time is it", "tell me the current time", "current time please",
        "what's the weather", "tell me the weather", "is it raining",
        "read my messages", "do I have any messages", "check my messages"
    ]
    labels = [
        "TIME", "TIME", "TIME",
        "WEATHER", "WEATHER", "WEATHER",
        "READ_MESSAGES", "READ_MESSAGES", "READ_MESSAGES"
    ]

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(commands)
    clf = LogisticRegression().fit(X, labels)

    # Save the trained model and vectorizer
    with open("intent_model.pkl", "wb") as f:
        pickle.dump((vectorizer, clf), f)

    print("✅ Intent model trained and saved successfully!")

if __name__ == "__main__":
    train_intent_model()
