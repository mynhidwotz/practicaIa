# -*- coding: utf-8 -*-

import json
import os
import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

VOCAB_SIZE = 10000
MAX_LENGTH = 200
EMBEDDING_DIM = 128
EPOCHS = 5
BATCH_SIZE = 64

# Cargar datos

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
print(f"muestras de entrenamiento: {len(x_train)}")
print(f"muestras de prueba: {len(x_test)}")

# Preprocesar datos
x_train = pad_sequences(x_train, maxlen=MAX_LENGTH)
x_test = pad_sequences(x_test, maxlen=MAX_LENGTH)


# Construir modelo
model = Sequential([
    Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
    LSTM(128, dropout=0.2, recurrent_dropout=0.2),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# Entrenar modelo

history = model.fit(
    x_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

# Evaluar modelo

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"loss en test: {loss:.4f}")
print(f"accuracy en test: {accuracy:.4f}")

# guardar modelo y metadatos

if not os.path.exists("models"):
    os.makedirs("models")

model.save("models/model.keras")
print("se guardado en models/model.keras")

#guardar metadatos
meta = {
    "vocab_size": VOCAB_SIZE,
    "maxlen": MAX_LENGTH,
    "embedding_dim": EMBEDDING_DIM,
    "test_accuracy": float(accuracy),
    "test_loss": float(loss)
}

with open("models/meta.json", "w") as f:
    json.dump(meta, f, indent=2)



print("fin de entrenamiento")
