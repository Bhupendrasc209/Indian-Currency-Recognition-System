import subprocess
import sys

CODE = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"


def speak(text):
    """Speak in a separate process so Streamlit does not freeze on Windows."""
    try:
        subprocess.run([sys.executable, "-c", CODE, text], check=True, timeout=20)
        return True
    except (subprocess.SubprocessError, OSError):
        return False
