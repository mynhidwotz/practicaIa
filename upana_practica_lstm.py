# -*- coding: utf-8 -*-
import json
import re
import os
from flask import Flask, request, jsonify
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow import keras
from deep_translator import GoogleTranslator

# Verificar y cargar modelo y metadatos
MODEL_PATH = "models/model.keras"
META_PATH = "models/meta.json"

if not os.path.exists("models"):
    os.makedirs("models")
    print("directorio 'models/' creado. Necesitas entrenar y guardar el modelo primero.")

model = None
meta = None
VOCAB = 10000
MAXLEN = 200

if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
    try:
        model = keras.models.load_model(MODEL_PATH)
        with open(META_PATH, 'r') as f:
            meta = json.load(f)
        VOCAB = meta["vocab_size"]
        MAXLEN = meta["maxlen"]
        print(f"Modelo cargado exitosamente desde {MODEL_PATH}")
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
else:
    print(f"Archivos del modelo no encontrados:")   

INDEX_FROM = 3
START_TOKEN = 1
OOV_TOKEN = 2
word_index = imdb.get_word_index()

def normalize(text: str) -> list[str]:
    t = text.lower()
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"n['’]t\b", " n't", t)
    return t.split()

def encode_text(text: str, vocab_size=10000, maxlen=200):
    tokens = [START_TOKEN]
    for tok in normalize(text):
        idx = word_index.get(tok, OOV_TOKEN) + INDEX_FROM
        if idx >= vocab_size:
            idx = OOV_TOKEN
        tokens.append(idx)
    return pad_sequences([tokens], maxlen=maxlen)

def translate_to_english(text):
    """Traduce de español a ingles automaticamente"""
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        return text  # Si falla la traducción, usa el texto original

# API Flask
app = Flask(__name__)

@app.post("/predict")
def predict():
    # Verificar que el modelo esté cargado
    if model is None:
        return jsonify({
            "error": "El modelo no está cargado."
        }), 503
    
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "El texto es requerido"}), 400

    try:
        # Traducir texto al inglés antes de procesarlo
        text_en = translate_to_english(text)
        X = encode_text(text_en, vocab_size=VOCAB, maxlen=MAXLEN)

        prob = float(model.predict(X, verbose=0)[0, 0])
        label = "positiva" if prob > 0.5 else "negativa"

        return jsonify({
            "texto_original": text,
            "texto_traducido": text_en,
            "label": label,
            "probabilidad": prob
        })
    except Exception as e:
        return jsonify({"error": f"Error en la predicción: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
