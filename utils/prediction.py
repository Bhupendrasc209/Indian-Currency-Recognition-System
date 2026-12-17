import json

import numpy as np
import tensorflow as tf

from config import CLASSES_PATH, LABELS, MODEL_PATH
from utils.preprocessing import preprocess


def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    if isinstance(names, dict):  # supports {"0": "name"} and {"name": 0}
        if all(str(k).isdigit() for k in names):
            names = [names[k] for k in sorted(names, key=int)]
        else:
            names = sorted(names, key=names.get)
    if sorted(names) != sorted(LABELS) or model.output_shape[-1] != len(names):
        raise ValueError("class_names.json does not match the model's 11 classes.")
    return model, names


def predict(model, names, rgb):
    probs = model.predict(preprocess(rgb), verbose=0)[0]
    if probs.min() < 0 or not np.isclose(probs.sum(), 1, atol=1e-3):
        raise ValueError("Model output is not a probability distribution.")
    best = int(np.argmax(probs))
    return names[best], float(probs[best]), dict(zip(names, map(float, probs)))
