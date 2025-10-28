# src/main_train.py
import os
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout


os.makedirs('models', exist_ok=True)

train_df = pd.read_csv(r"D:\MascotAI\data\train.csv")
val_df = pd.read_csv(r"D:\MascotAI\data\val.csv")
test_df = pd.read_csv(r"D:\MascotAI\data\test.csv")


train_df = train_df[train_df['emotion'].str.lower().str.strip() == 'joy']
val_df = val_df[val_df['emotion'].str.lower().str.strip() == 'joy']
test_df = test_df[test_df['emotion'].str.lower().str.strip() == 'joy']

print(f"Training samples (joy only): {len(train_df)}")
print(f"Validation samples (joy only): {len(val_df)}")
print(f"Test samples (joy only): {len(test_df)}")


X_train = train_df['text'].astype(str).tolist()
X_val = val_df['text'].astype(str).tolist()
X_test = test_df['text'].astype(str).tolist()

# Labels are all "joy" → just ones
y_train = np.ones(len(X_train))
y_val = np.ones(len(X_val))
y_test = np.ones(len(X_test))


max_words = 5000
max_len = 50

tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_val_seq = tokenizer.texts_to_sequences(X_val)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post')
X_val_pad = pad_sequences(X_val_seq, maxlen=max_len, padding='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post')


with open('models/tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)


embedding_dim = 128

model = Sequential([
    Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_len),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  # single output neuron
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()


history = model.fit(
    X_train_pad, y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_val_pad, y_val),
    verbose=1
)


test_loss, test_acc = model.evaluate(X_test_pad, y_test)
print(f"Test Accuracy: {test_acc:.4f}")


model.save('models/emotion_lstm_model.h5')
print("✅ Joy-only model and tokenizer saved successfully!")
