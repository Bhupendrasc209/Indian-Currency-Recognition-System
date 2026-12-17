# Indian Currency Recognition System
Streamlit app that identifies Indian banknote denominations (11 classes) with a trained
Keras model. It does not verify whether a note is genuine.

## Structure
    app.py                  interface
    config.py               model path, preprocessing, thresholds
    auth/authentication.py  login and account setup
    utils/                  preprocessing.py, prediction.py, audio.py
    model/                  class_names.json and your final_model.keras

## Setup (Windows 11, VS Code terminal, Python 3.12 64-bit)
    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt

1. Copy your model to `model\final_model.keras` (for `.h5`, change `MODEL_PATH` in config.py).
2. Set `PREPROCESSING` and `RESIZE` in config.py to match your training code.
3. Create the login: `.venv\Scripts\python -m auth.authentication`
4. Run: `.venv\Scripts\python -m streamlit run app.py` and open http://localhost:8501

The dataset is not needed to run the app.

## Check before your demo
Test at least two notes of every class. A wrong PREPROCESSING value gives no error,
only wrong answers.

## Limitations
The model always picks one of its 11 classes. Quality checks and the confidence threshold
reject some bad photos, but foreign notes or random objects can still be accepted with high
confidence. Reliable rejection needs a separate currency / not-currency classifier.

## Common errors
- **Model not found:** check the file name; Windows may hide a double extension.
- **Model fails to load:** install the TensorFlow version used in training
  (run `print(tf.__version__)` there). PyTorch models will not work with this app.
- **Good photos rejected:** adjust the limits in config.py.
- **No sound:** check Windows voices and volume, and click Replay audio if autoplay is blocked.
- **Camera not working:** allow camera access in the browser.
