# app/gui.py
import os
import tkinter as tk
from tkinter import messagebox, scrolledtext
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from PIL import Image, ImageTk
import joblib
import numpy as np

# ---------- PATH SETUP ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "src", "models", "spam_clf.joblib"))
VECTORIZER_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "src", "models", "tfidf_vectorizer.joblib"))
LOGO_PATH = os.path.abspath(os.path.join(BASE_DIR, "resources", "logo.png"))


# ---------- LOAD MODEL ----------
def load_model_and_vectorizer():
    try:
        print(" Loading model from:", MODEL_PATH)
        print(" Loading vectorizer from:", VECTORIZER_PATH)

        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)

        print(" Model and Vectorizer loaded successfully.")
        return model, vectorizer
    except Exception as e:
        print(" Error loading model/vectorizer:", e)
        return None, None


def predict_message(model, vectorizer, message):
    """Return prediction label and probability."""
    if not model or not vectorizer:
        return None, None

    if not message.strip():
        return None, None

    message = message.lower().strip()
    X = vectorizer.transform([message])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    label = "Spam" if pred == 1 else "Not Spam"
    return label, prob


# ---------- MAIN APP ----------
class SpamApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("Spam Email Classifier")
        self.geometry("750x600")
        self.resizable(False, False)

        # Load model
        self.model, self.vectorizer = load_model_and_vectorizer()

        # Header Section
        self.create_header()

        # Text Input
        self.create_text_input()

        # Buttons
        self.create_buttons()

        # Result Display
        self.create_result_display()

    def create_header(self):
        try:
            img = Image.open(LOGO_PATH)
            img = img.resize((120, 120))
            self.logo_img = ImageTk.PhotoImage(img)
            logo_label = ttk.Label(self, image=self.logo_img, anchor="center")
            logo_label.pack(pady=(10, 5))
        except Exception as e:
            print(" Logo not found:", e)

        title = ttk.Label(
            self,
            text="Spam Email Classifier",
            font=("Helvetica", 20, "bold"),
            anchor="center",
        )
        title.pack(pady=(5, 0))

        subtitle = ttk.Label(
            self,
            text="Enter your message below and click Predict",
            font=("Helvetica", 11),
        )
        subtitle.pack(pady=(0, 10))

    def create_text_input(self):
        self.text_area = scrolledtext.ScrolledText(
            self, wrap=tk.WORD, height=10, font=("Helvetica", 11)
        )
        self.text_area.pack(fill=tk.BOTH, expand=False, padx=20, pady=10)

    def create_buttons(self):
        frame = ttk.Frame(self)
        frame.pack(pady=10)

        self.predict_btn = ttk.Button(
            frame, text="Predict", bootstyle=SUCCESS, width=18, command=self.on_predict
        )
        self.predict_btn.grid(row=0, column=0, padx=10)

        self.clear_btn = ttk.Button(
            frame, text="Clear", bootstyle=SECONDARY, width=18, command=self.on_clear
        )
        self.clear_btn.grid(row=0, column=1, padx=10)

    def create_result_display(self):
        self.result_frame = ttk.Labelframe(self, text="Result", padding=15)
        self.result_frame.pack(fill=tk.X, padx=20, pady=10)

        self.result_label = ttk.Label(
            self.result_frame, text="Prediction: —", font=("Helvetica", 14, "bold")
        )
        self.result_label.pack(anchor="w", pady=5)

        self.prob_label = ttk.Label(
            self.result_frame, text="Spam Probability: —", font=("Helvetica", 12)
        )
        self.prob_label.pack(anchor="w")

    # ---------- Button Actions ----------
    def on_predict(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("Info", "Please enter a message to classify.")
            return

        if not self.model or not self.vectorizer:
            messagebox.showerror(
                "Error", "Model not found. Please train using 'src/train_model.py'."
            )
            return

        label, prob = predict_message(self.model, self.vectorizer, text)
        if label is None:
            messagebox.showerror("Error", "Could not classify message.")
            return

        # --- Display inside GUI ---
        color = "danger" if label == "Spam" else "success"
        self.result_label.configure(
            text=f"Prediction: {label}", bootstyle=color
        )
        self.prob_label.configure(
            text=f"Spam Probability: {prob * 100:.2f}%"
        )

        # Also show popup
        messagebox.showinfo("Prediction Result", f"{label}\n\nSpam Probability: {prob*100:.2f}%")

        print(f" Predicted: {label} ({prob * 100:.2f}%)")  # Debug log

    def on_clear(self):
        self.text_area.delete("1.0", tk.END)
        self.result_label.configure(text="Prediction: —", bootstyle="default")
        self.prob_label.configure(text="Spam Probability: —")


# ---------- Run App ----------
if __name__ == "__main__":
    app = SpamApp()
    app.mainloop()
