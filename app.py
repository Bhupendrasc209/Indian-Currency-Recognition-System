
from datetime import datetime

import pandas as pd
import streamlit as st

from auth.authentication import register_user, verify
from config import FORMATS, IMG_SIZE, LABELS
from utils.audio import speak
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


# ---------------- LOGIN AND SIGNUP ----------------

def login_page():

    _, middle, _ = st.columns([1, 1.2, 1])

    with middle:

        st.title("Currency Recognition")
        st.write("Welcome! Login or create your account.")

        login_tab, signup_tab = st.tabs(
            ["Login", "Sign Up"]
        )

        # LOGIN
        with login_tab:

            with st.form("login_form"):

                name = st.text_input("Username")

                password = st.text_input(
                    "Password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Log in",
                    type="primary",
                    use_container_width=True
                )

                if submitted:

                    try:

                        if verify(name, password):

                            state.user = name.strip()
                            st.rerun()

                        else:

                            st.error(
                                "Wrong username or password."
                            )

                    except Exception as error:

                        st.error(f"Login failed: {error}")

        # SIGN UP
        with signup_tab:

            with st.form("signup_form"):

                new_name = st.text_input(
                    "Choose username"
                )

                new_password = st.text_input(
                    "Create password",
                    type="password"
                )

                confirm_password = st.text_input(
                    "Confirm password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True
                )

                if submitted:

                    if new_password != confirm_password:

                        st.error("Passwords do not match.")

                    else:

                        try:

                            register_user(
                                new_name,
                                new_password
                            )

                            st.success(
                                "Account created successfully! "
                                "Please log in."
                            )

                        except ValueError as error:

                            st.error(str(error))

                        except Exception as error:

                            st.error(
                                f"Registration failed: {error}"
                            )


# ---------------- DASHBOARD ----------------

def dashboard():

    st.title("Dashboard")

    if not state.history:

        st.info(
            "No predictions yet. "
            "Open Recognize currency to add one."
        )

        return

    df = pd.DataFrame(state.history)

    a, b, c = st.columns(3)

    a.metric(
        "Total predictions",
        len(df)
    )

    b.metric(
        "Most frequent",
        " / ".join(df["Predicted class"].mode())
    )

    c.metric(
        "Average confidence",
        f"{df['Confidence (%)'].mean():.1f}%"
    )

    st.subheader("Prediction distribution")

    st.bar_chart(
        df["Predicted class"].value_counts()
    )


# ---------------- CURRENCY RECOGNITION ----------------

def recognize():

    st.title("Recognize currency")

    source = st.radio(
        "Image source",
        ["Upload", "Camera"],
        horizontal=True
    )

    if source == "Upload":

        file = st.file_uploader(
            "Currency image",
            type=FORMATS
        )

    else:

        file = st.camera_input(
            "Hold one note flat and fill the frame"
        )

    if not file:

        state.result = None
        return

    data = file.getvalue()

    try:

        rgb = load_rgb(data)

    except Exception:

        st.error(
            "This file could not be read as an image. "
            "Try another file."
        )

        return

    left, right = st.columns(2)

    left.image(
        rgb,
        caption=getattr(file, "name", "Camera image"),
        width="stretch"
    )

    with right:

        if st.button(
            "Recognize Currency",
            type="primary"
        ):

            try:

                model, names = get_assets()

                name, confidence, probs = predict(
                    model,
                    names,
                    rgb
                )

            except Exception as error:

                st.error(
                    f"Recognition failed: {error}"
                )

                return

            state.result = (
                data,
                name,
                confidence,
                probs
            )

            state.history.append({

                "Image name": getattr(
                    file,
                    "name",
                    "Camera image"
                ),

                "Predicted class": name,

                "Confidence (%)": round(
                    confidence * 100,
                    2
                ),

                "Date and time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),

            })

        if not state.result or state.result[0] != data:

            return

        _, name, confidence, probs = state.result

        st.success(
            f"Predicted: {label(name)}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2%}"
        )

        if st.button("Speak result"):

            value, variant, number = LABELS[name]

            if not speak(
                f"{number} rupees {variant} note"
            ):

                st.warning(
                    "Audio could not be played."
                )

        st.subheader("All probabilities")

        for key, p in sorted(
            probs.items(),
            key=lambda item: -item[1]
        ):

            st.progress(
                min(p, 1.0),
                text=f"{key}: {p:.2%}"
            )


# ---------------- MODEL INFORMATION ----------------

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
            ],

        }).set_index("Property")
    )

    st.subheader("Supported denominations")

    st.write(
        ", ".join(
            label(name)
            for name in LABELS
        )
    )


# ---------------- PREDICTION HISTORY ----------------

def history():

    st.title("Prediction history")

    if not state.history:

        st.info(
            "No predictions in this session."
        )

        return

    st.dataframe(
        pd.DataFrame(state.history),
        hide_index=True,
        width="stretch"
    )

    if st.button("Clear history"):

        state.history = []
        st.rerun()


# ---------------- MAIN APPLICATION ----------------

if not state.user:

    login_page()

else:

    pages = {

        "Dashboard": dashboard,

        "Recognize currency": recognize,

        "Model information": model_info,

        "Prediction history": history

    }

    st.sidebar.title("Currency Recognition")

    st.sidebar.write(
        f"Signed in as {state.user}"
    )

    choice = st.sidebar.radio(
        "Go to",
        list(pages)
    )

    if st.sidebar.button("Log out"):

        state.clear()
        st.rerun()

    pages[choice]()
