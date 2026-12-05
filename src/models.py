import keras
from keras import layers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def build_baseline():
    return make_pipeline(
        TfidfVectorizer(max_features=10000, ngram_range=(1, 2)),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def build_rnn(kind, vocab_size, max_len, embedding_dim, units, dropout, learning_rate, num_classes=6):

    recurrent = {"simple_rnn": layers.SimpleRNN, "lstm": layers.LSTM}[kind]
    model = keras.Sequential(
        [
            keras.Input(shape=(max_len,)),
            layers.Embedding(vocab_size, embedding_dim, mask_zero=True),
            recurrent(units),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name=kind,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",   # labels one-hot + softmax
        metrics=["accuracy"],
    )
    return model