# src/emotion_detector.py
import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

class EmotionDetector:
    def __init__(self, model_path=None, tokenizer_path=None, max_len=50):
       
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models")

        self.model_path = model_path or os.path.join(model_dir, "emotion_lstm_model.h5")
        self.tokenizer_path = tokenizer_path or os.path.join(model_dir, "tokenizer.pkl")

        # Load model (without optimizer for compatibility)
        self.model = load_model(self.model_path, compile=False)

        # Load tokenizer
        with open(self.tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)

        self.max_len = max_len

    def predict_emotion(self, text):
        
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=self.max_len, padding='post')
        prob = self.model.predict(padded, verbose=0)[0][0]

        return {"emotion": "joy", "confidence": float(prob)}


# ✅ Quick test
if __name__ == "__main__":
    try:
        detector = EmotionDetector()
        test_texts = [
            "I am so thrilled to see you today!",
            "It’s a gloomy day outside."
        ]
        for text in test_texts:
            result = detector.predict_emotion(text)
            print(f"Text: {text}")
            print(f"Predicted Emotion: {result['emotion']} (confidence: {result['confidence']:.4f})\n")
    except FileNotFoundError as e:
        print(f"Error: {e}. Please check that the model and tokenizer exist in 'models/' folder.")
