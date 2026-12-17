
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from auth.authentication import load_users, verify
from config import FORMATS, IMG_SIZE, LABELS
from utils.prediction import load_assets, predict
from utils.preprocessing import load_rgb

st.set_page_config(
    page_title="Indian Currency Recognition",
    page_icon="💵",
    layout="wide"
)

state = st.session_state
state.setdefault("user", None)
state.setdefault("history", [])
state.setdefault("result", None)

get_assets = st.cache_resource(load_assets)


def label(name):
    value, variant, _ = LABELS[name]
    return f"{value} ({variant} note)" if variant else value


def login_page():
    _, middle, _ = st.columns([1, 1.2, 1])

    with middle:
        st.title("💵 Currency Recognition")
        st.write("Login to access the currency recognition system.")

        if not load_users():
            st.info("No account found. Check your user configuration.")

        with st.form("login"):
            name = st.text_input("Username")
            password = st.text_input("Password", type="password")

            if st.form_submit_button("Log in", type="primary"):
                if verify(name, password):
                    state.user = name
                    st.rerun()
                else:
                    st.error("Wrong username or password.")


def dashboard():
    st.title("Dashboard")

    if not state.history:
        st.info("No predictions yet. Open Recognize currency to begin.")
        return

    df = pd.DataFrame(state.history)

    a, b, c = st.columns(3)

    a.metric("Total predictions", len(df))
    b.metric("Most frequent", " / ".join(df["Predicted class"].mode()))
    c.metric("Average confidence", f"{df['Confidence (%)'].mean():.1f}%")

    st.subheader("Prediction distribution")
    st.bar_chart(df["Predicted class"].value_counts())


def recognize():
    st.title("Recognize currency")

    source = st.radio(
        "Image source",
        ["Upload", "Camera"],
        horizontal=True
    )

    if source == "Upload":
        file = st.file_uploader(
            "Upload currency image",
            type=FORMATS
        )
    else:
        file = st.camera_input("Hold one note flat and fill the frame")

    if not file:
        state.result = None
        return

    data = file.getvalue()

    try:
        rgb = load_rgb(data)
    except Exception:
        st.error("This file could not be read as an image. Try another file.")
        return

    left, right = st.columns(2)

    left.image(
        rgb,
        caption=getattr(file, "name", "Camera image"),
        width="stretch"
    )

    with right:
        if st.button("Recognize Currency", type="primary"):
            try:
                model, names = get_assets()
                name, confidence, probs = predict(model, names, rgb)

                state.result = (data, name, confidence, probs)

                state.history.append({
                    "Image name": getattr(file, "name", "Camera image"),
                    "Predicted class": name,
                    "Confidence (%)": round(confidence * 100, 2),
                    "Date and time": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    )
                })

            except Exception as error:
                st.error(f"Recognition failed: {error}")
                return

        if not state.result or state.result[0] != data:
            return

        _, name, confidence, probs = state.result

        st.success(f"Predicted: {label(name)}")
        st.metric("Confidence", f"{confidence:.2%}")

        # Browser-based speech output
        value, variant, number = LABELS[name]
        speech_text = f"{number} rupees {variant} note"

        if st.button("🔊 Speak result"):
            components.html(
                f"""
                <script>
                    const message = {speech_text!r};
                    window.speechSynthesis.cancel();

                    const speech = new SpeechSynthesisUtterance(message);
                    speech.lang = "en-IN";
                    speech.rate = 0.9;

                    window.speechSynthesis.speak(speech);
                </script>
                """,
                height=0
            )
            st.success("Speech requested. Check your browser audio settings.")

        st.subheader("All probabilities")

        for key, probability in sorted(
            probs.items(),
            key=lambda item: -item[1]
        ):
            st.progress(
                min(probability, 1.0),
                text=f"{key}: {probability:.2%}"
            )


def model_info():
    st.title("Model information")

    st.table(
        pd.DataFrame({
            "Property": [
                "Architecture",
                "Framework",
                "Input",
                "Classes"
            ],
            "Value": [
                "MobileNetV2",
                "TensorFlow / Keras",
                f"{IMG_SIZE} × {IMG_SIZE} × 3",
                str(len(LABELS))
            ]
        }).set_index("Property")
    )

    st.subheader("Supported denominations")
    st.write(", ".join(label(name) for name in LABELS))


def history():
    st.title("Prediction history")

    if not state.history:
        st.info("No predictions in this session.")
        return

    st.dataframe(
        pd.DataFrame(state.history),
        hide_index=True,
        width="stretch"
    )

    if st.button("Clear history"):
        state.history = []
        st.rerun()


# Main application
if not state.user:
    login_page()

else:
    pages = {
        "Dashboard": dashboard,
        "Recognize currency": recognize,
        "Model information": model_info,
        "Prediction history": history
    }

    st.sidebar.title("💵 Currency Recognition")
    st.sidebar.write(f"Signed in as {state.user}")

    choice = st.sidebar.radio("Go to", list(pages))

    if st.sidebar.button("Log out"):
        state.clear()
        st.rerun()

    pages[choice]()
