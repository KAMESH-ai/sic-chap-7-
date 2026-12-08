# Unit 4 Keras neural text classification architectures and CV helpers.
import os
import random

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import torch
from keras import callbacks, layers, regularizers
from keras.src.legacy.preprocessing.text import Tokenizer
from keras.utils import pad_sequences

from src.data import make_tfidf_union

MAX_WORDS = 8000
MAX_LEN = 160


def set_seed(seed=42):
    """Ensure deterministic training across Python, NumPy, PyTorch, and Keras."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)


def build_keras_seq(vocab_size, num_classes):
    """Keras Tokenizer + Embedding + GlobalAveragePooling1D classifier."""
    model = keras.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(vocab_size, 64),
        layers.SpatialDropout1D(0.3),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model


def build_keras_tfidf_seq(vocab_size, tf_dim, num_classes):
    """Keras Functional API combining sequence embeddings with Word+Char TF-IDF features."""
    in_seq = layers.Input(shape=(MAX_LEN,), name="seq")
    x1 = layers.Embedding(vocab_size, 32)(in_seq)
    x1 = layers.SpatialDropout1D(0.3)(x1)
    x1 = layers.GlobalAveragePooling1D()(x1)

    in_tf = layers.Input(shape=(tf_dim,), name="tfidf")
    x2 = layers.Dropout(0.4)(in_tf)
    x2 = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x2)

    merged = layers.Concatenate()([x1, x2])
    merged = layers.Dropout(0.4)(merged)
    out = layers.Dense(num_classes, activation="softmax")(merged)
    model = keras.Model([in_seq, in_tf], out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model


def _pad_texts(tok, *splits):
    return [
        pad_sequences(tok.texts_to_sequences(s), maxlen=MAX_LEN, padding="post", truncating="post")
        for s in splits
    ]


def fit_predict_keras_seq(X_tr, y_tr, X_val, y_val, X_eval, num_classes, seed):
    """Fit a Keras sequence embedding model with early stopping and return eval probabilities."""
    set_seed(seed)
    tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tok.fit_on_texts(X_tr)
    seq_tr, seq_val, seq_ev = _pad_texts(tok, X_tr, X_val, X_eval)
    vocab_size = min(MAX_WORDS, len(tok.word_index) + 1)
    model = build_keras_seq(vocab_size, num_classes)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(seq_tr, y_tr, validation_data=(seq_val, y_val), epochs=35, batch_size=32,
              callbacks=[es], verbose=0)
    return model.predict(seq_ev, verbose=0)


def fit_predict_keras_tfidf_seq(X_tr, y_tr, X_val, y_val, X_eval, num_classes, seed):
    """Fit the Keras TF-IDF + Sequence Functional model with early stopping."""
    set_seed(seed)
    vec = make_tfidf_union()
    tf_tr = vec.fit_transform(X_tr).toarray().astype("float32")
    tf_val = vec.transform(X_val).toarray().astype("float32")
    tf_ev = vec.transform(X_eval).toarray().astype("float32")

    tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tok.fit_on_texts(X_tr)
    seq_tr, seq_val, seq_ev = _pad_texts(tok, X_tr, X_val, X_eval)

    vocab_size = min(MAX_WORDS, len(tok.word_index) + 1)
    model = build_keras_tfidf_seq(vocab_size, tf_tr.shape[1], num_classes)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit([seq_tr, tf_tr], y_tr, validation_data=([seq_val, tf_val], y_val),
              epochs=25, batch_size=32, callbacks=[es], verbose=0)
    return model.predict([seq_ev, tf_ev], verbose=0)
