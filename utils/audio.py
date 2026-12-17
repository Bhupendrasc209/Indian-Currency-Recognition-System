
import streamlit.components.v1 as components
import json


def speak(text):
    try:
        safe_text = json.dumps(str(text))
        components.html(
            f"""
            <script>
                const text = {safe_text};
                window.speechSynthesis.cancel();
                const utterance = new SpeechSynthesisUtterance(text);
                utterance.lang = "en-IN";
                utterance.rate = 0.9;
                window.speechSynthesis.speak(utterance);
            </script>
            """,
            height=0,
        )
        return True
    except Exception:
        return False
