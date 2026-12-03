import json
from collections import Counter

import numpy as np
from keras.utils import pad_sequences, to_categorical
from sklearn.utils.class_weight import compute_class_weight

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"


def tokenize(text):
    return text.split()


def build_vocab(texts, vocab_size):
    all_words = []

    for t in texts:
        tokens = tokenize(t)

        for w in tokens:
            all_words.append(w)

    counter = Counter(all_words)

    vocab = {PAD_TOKEN: 0, OOV_TOKEN: 1}
    for i, (word, _) in enumerate(counter.most_common(vocab_size - 2), start=2):
        vocab[word] = i
    return vocab


def texts_to_sequences(texts, vocab):
    oov = vocab[OOV_TOKEN]
    sequences = []

    for t in texts:
        tokens = tokenize(t)

        sequence = []

        for w in tokens:
            index = vocab.get(w, oov)
            sequence.append(index)

        sequences.append(sequence)

    return sequences


def pad(sequences, max_len):
    return pad_sequences(sequences, maxlen=max_len, padding="pre", truncating="post")


def prepare(texts, vocab, max_len):
    return pad(texts_to_sequences(texts, vocab), max_len)


def choose_max_len(texts, percentile=95):
    lengths = [len(tokenize(t)) for t in texts]
    return int(np.percentile(lengths, percentile))


def encode_labels(labels, num_classes=6):
    return to_categorical(labels, num_classes=num_classes)


def get_class_weights(labels):
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)