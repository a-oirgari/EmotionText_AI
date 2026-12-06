import json
import time

import keras

from src.cleaning import clean_dataframe
from src.config import CONFIG, EMOTIONS, MODELS_DIR
from src.data_loader import load_emotion
from src.evaluate import compute_metrics, print_report
from src.models import build_rnn
from src.preprocessing import (build_vocab, choose_max_len, encode_labels,
                               get_class_weights, prepare, save_vocab)


def main(kind="lstm"):
    prep, mdl = CONFIG["preprocessing"], CONFIG["model"]
    keras.utils.set_random_seed(CONFIG["seed"])
    MODELS_DIR.mkdir(exist_ok=True)

    # 1 Chargement + nettoyage
    data = load_emotion()
    train = clean_dataframe(data["train"])
    val = clean_dataframe(data["validation"])
    test = clean_dataframe(data["test"])

    # 2 Préparation
    vocab = build_vocab(train["clean_text"], prep["vocab_size"])
    max_len = choose_max_len(train["clean_text"], prep["max_len_percentile"])
    X_train, X_val, X_test = (prepare(d["clean_text"], vocab, max_len) for d in (train, val, test))
    y_train, y_val = encode_labels(train["label"]), encode_labels(val["label"])
    class_weights = get_class_weights(train["label"])

    # 3 Modèle
    model = build_rnn(kind, len(vocab), max_len, mdl["embedding_dim"], mdl["units"],
                      mdl["dropout"], mdl["learning_rate"])
    model.summary()

    # 4 Entraînement
    model_path = MODELS_DIR / "emotion_model.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=mdl["patience"],
                                      restore_best_weights=True),
    ]
    start = time.time()
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=mdl["epochs"],
              batch_size=mdl["batch_size"], class_weight=class_weights, callbacks=callbacks)
    print(f"Durée d'entraînement : {time.time() - start:.1f} s")

    # 5 Évaluation finale sur le test
    best = keras.models.load_model(model_path)
    y_pred = best.predict(X_test).argmax(axis=1)
    print(compute_metrics(test["label"].values, y_pred))
    print_report(test["label"].values, y_pred)

    # 6 Sauvegarde
    save_vocab(vocab, MODELS_DIR / "vocab.json")
    with open(MODELS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump({"max_len": max_len, "vocab_size": len(vocab), "emotions": EMOTIONS, "model": kind}, f)


