import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import IMG_SIZE


def load_rgb(data):
    """Decode image bytes to RGB, with OpenCV as in training."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Fallback for formats OpenCV cannot read, such as ICO and some GIFs
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    return np.array(image.convert("RGB"))


def preprocess(rgb):
    """Resize only. Pixels stay 0-255: the model preprocesses internally."""
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.expand_dims(resized.astype(np.float32), axis=0)
