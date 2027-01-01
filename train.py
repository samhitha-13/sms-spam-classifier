import re
import string
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Download English stopwords (only needed the first time)
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", " ", text)  # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


# 1. Load the tab-separated dataset
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
)
print(f"Loaded {len(df)} messages")
print(df["label"].value_counts(), "\n")

# 2. Clean text and convert labels (ham=0, spam=1)
df["clean_message"] = df["message"].apply(clean_text)
df["target"] = df["label"].map({"ham": 0, "spam": 1})

# 3. Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"],
    df["target"],
    test_size=0.2,
    random_state=42,
    stratify=df["target"],
)

# 4. Turn text into numbers with TF-IDF
vectorizer = TfidfVectorizer(max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train & compare two models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

best_name = None
best_model = None
best_acc = 0.0

for name, clf in models.items():
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = clf

# 6. Save the best model and vectorizer
joblib.dump(best_model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
print(f"Saved best model ({best_name}) and vectorizer to models/")