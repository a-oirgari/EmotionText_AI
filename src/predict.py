import json

import keras

from src.cleaning import clean_text
from src.config import EMOTIONS, MODELS_DIR
from src.preprocessing import load_vocab, prepare

_cache = {}


def _load():
    if not _cache:
        _cache["model"] = keras.models.load_model(MODELS_DIR / "emotion_model.keras")
        _cache["vocab"] = load_vocab(MODELS_DIR / "vocab.json")
        with open(MODELS_DIR / "config.json", encoding="utf-8") as f:
            _cache["max_len"] = json.load(f)["max_len"]
    return _cache


def predict_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Le texte doit être une chaîne non vide.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Le texte ne contient aucune lettre exploitable après nettoyage.")

    art = _load()
    X = prepare([cleaned], art["vocab"], art["max_len"])
    probs = art["model"].predict(X, verbose=0)[0]
    best = int(probs.argmax())
    return {
        "emotion": EMOTIONS[best],
        "probabilities": {e: round(float(p), 4) for e, p in zip(EMOTIONS, probs)},
    }


