# src/utils.py
import joblib
import os

def load_model_vectorizer(model_path=None, vectorizer_path=None):
    """
    Load the trained model and TF-IDF vectorizer.
    - If model_path/vectorizer_path provided, load from those.
    - Otherwise, auto-locate in src/models or models folder.
    Returns: (vectorizer, model)
    """
    # Try given paths first
    if model_path and vectorizer_path:
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
            print(f" Loaded model: {model_path}")
            print(f" Loaded vectorizer: {vectorizer_path}")
            return vectorizer, model
        else:
            raise FileNotFoundError(f" Files not found:\n{model_path}\n{vectorizer_path}")

    # Otherwise, auto-detect
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
    candidates = [
        os.path.join(base_dir, "src", "models"),
        os.path.join(base_dir, "models"),
        os.path.join(base_dir, "src"),
        base_dir
    ]

    for c in candidates:
        model_file = os.path.join(c, "spam_clf.joblib")
        vectorizer_file = os.path.join(c, "tfidf_vectorizer.joblib")
        if os.path.exists(model_file) and os.path.exists(vectorizer_file):
            model = joblib.load(model_file)
            vectorizer = joblib.load(vectorizer_file)
            print(f" Loaded model from: {model_file}")
            print(f" Loaded vectorizer from: {vectorizer_file}")
            return vectorizer, model

    raise FileNotFoundError(
        "Model files not found! Please run src/train_model.py to generate:\n"
        "spam_clf.joblib and tfidf_vectorizer.joblib"
    )
