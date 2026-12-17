from pathlib import Path

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "currency_model.keras"
CLASSES_PATH = BASE / "models" / "class_names.json"
SECRETS_PATH = BASE / ".streamlit" / "secrets.toml"
IMG_SIZE = 224
FORMATS = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif", "ico", "ppm", "pgm", "pbm"]
LABELS = {
    "fifty_new": ("₹50", "new", 50), "fifty_old": ("₹50", "old", 50),
    "five_hundred": ("₹500", "", 500), "hundred_new": ("₹100", "new", 100),
    "hundred_old": ("₹100", "old", 100), "ten_new": ("₹10", "new", 10),
    "ten_old": ("₹10", "old", 10), "twenty_new": ("₹20", "new", 20),
    "twenty_old": ("₹20", "old", 20), "two_hundred": ("₹200", "", 200),
    "two_thousand": ("₹2000", "", 2000),
}
