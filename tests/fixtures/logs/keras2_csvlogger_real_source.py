"""A real Keras 2 run with a `CSVLogger`: its console output and its file.

The model and data of `keras2_real_source.py` (a small MLP on scikit-learn's
bundled digits, nothing downloaded, a learning rate that drops on a plateau),
with `tf.keras.callbacks.CSVLogger` writing `training.csv` beside the console
output. One run writes both, so the two can be held to each other.

    Needs:  pip install "tensorflow==2.15.*" scikit-learn
    Run:    python keras2_csvlogger_real_source.py > keras2_csvlogger_real.log 2>&1
            (writes keras2_csvlogger_real.csv beside it)

Run from a neutral folder. Neither file is edited afterwards.
"""

from __future__ import annotations

import logging
import os
import warnings

# TensorFlow's start-up notices and Python warnings print the paths of the files
# that raised them; a fixture carries no machine paths. Importing it logs one
# such notice, so logging goes off before the import.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import tensorflow as tf  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

tf.keras.utils.set_random_seed(7)

x, y = load_digits(return_X_y=True)
x_train, x_val, y_train, y_val = train_test_split(
    x / 16.0, y, test_size=0.25, random_state=7, stratify=y
)
model = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(64,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ]
)
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.05),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=12,
    batch_size=32,
    verbose=2,
    callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=0.5),
        tf.keras.callbacks.CSVLogger("keras2_csvlogger_real.csv"),
    ],
)
