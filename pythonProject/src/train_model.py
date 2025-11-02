# src/train_model.py
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE  # NEW - handle imbalance

from src.data_preparation import load_data, preprocess_df

MODEL_DIR = 'models'
VECT_FILE = os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib')
MODEL_FILE = os.path.join(MODEL_DIR, 'spam_clf.joblib')

def train(save=True):
    # -----------------------------
    # 1. Load and preprocess data
    # -----------------------------
    df = load_data('data/spam.csv')
    df = preprocess_df(df)
    X = df['cleaned_message']
    y = df['label'].map({'ham': 0, 'spam': 1})  # 0 = ham, 1 = spam

    # -----------------------------
    # 2. Split data
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # -----------------------------
    # 3. TF-IDF with better feature range
    # -----------------------------
    vect = TfidfVectorizer(
        ngram_range=(1, 3),  # 1-gram, 2-gram, 3-gram — captures spammy phrases
        max_df=0.9,
        min_df=1,
        stop_words='english'
    )
    X_train_tfidf = vect.fit_transform(X_train)
    X_test_tfidf = vect.transform(X_test)

    # -----------------------------
    # 4. Handle class imbalance using SMOTE
    # -----------------------------
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_tfidf, y_train)

    # -----------------------------
    # 5. Train a stronger Logistic Regression model
    # -----------------------------
    clf = LogisticRegression(
        max_iter=2000,
        class_weight='balanced',   # gives more weight to minority (spam)
        solver='liblinear',
        penalty='l2',
        C=1.0
    )
    clf.fit(X_train_res, y_train_res)

    # -----------------------------
    # 6. Evaluate model
    # -----------------------------
    preds = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    print(" Test Accuracy:", acc)
    print("\n Classification Report:\n", classification_report(y_test, preds))
    print("\n Confusion Matrix:\n", confusion_matrix(y_test, preds))

    # -----------------------------
    # 7. Save model + vectorizer
    # -----------------------------
    if save:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(vect, VECT_FILE)
        joblib.dump(clf, MODEL_FILE)
        print(f"\n Saved vectorizer -> {VECT_FILE}")
        print(f" Saved model -> {MODEL_FILE}")

    return vect, clf


if __name__ == '__main__':
    train()
