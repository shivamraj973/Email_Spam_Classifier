import pandas as pd
import os
import nltk
import re
from nltk.corpus import stopwords

# STOPWORDS setup
STOPWORDS = set(stopwords.words('english'))

def load_data(path='data/spam.csv'):
    """
    Loads dataset and returns dataframe
    """
    # 🔧 Build full absolute path dynamically
    base_path = os.path.dirname(os.path.dirname(__file__))  # one level up from /src/
    full_path = os.path.join(base_path, path)

    print(" Looking for dataset at:", full_path)  # Debug print

    try:
        df = pd.read_csv(full_path, encoding='latin-1')
    except FileNotFoundError:
        raise FileNotFoundError(f" File not found at {full_path}")

    # Keep only required columns
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    return df

def preprocess_df(df):
    """
    Cleans and preprocesses the text messages.
    - Removes special characters, numbers, punctuation
    - Converts to lowercase
    - Removes stopwords
    """
    cleaned_messages = []

    for msg in df['message']:
        # Convert to lowercase
        msg = msg.lower()

        # Remove special characters and numbers
        msg = re.sub(r'[^a-zA-Z\s]', '', msg)

        # Remove stopwords
        words = [word for word in msg.split() if word not in STOPWORDS]

        cleaned_text = " ".join(words)
        cleaned_messages.append(cleaned_text)

    df['cleaned_message'] = cleaned_messages
    return df

def clean_text(text):
    """
    Cleans a single input message — used by the GUI.
    Removes special characters, numbers, punctuation,
    converts to lowercase, and removes stopwords.
    """
    # Convert to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove stopwords
    words = [word for word in text.split() if word not in STOPWORDS]

    cleaned_text = " ".join(words)
    return cleaned_text
