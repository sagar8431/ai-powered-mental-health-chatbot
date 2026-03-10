import streamlit as st
import pandas as pd
from streamlit_mic_recorder import mic_recorder
from chatbot.chatbot_engine import generate_response
import whisper
import tempfile
import numpy as np
import os
from datetime import datetime

# Try to import heavy vision dependencies gracefully so the rest of the app still runs
try:
    import cv2
    from deepface import DeepFace
    from streamlit_webrtc import webrtc_streamer
    _CV2_AVAILABLE = True
except Exception as _e:
    cv2 = None  # type: ignore[assignment]
    DeepFace = None  # type: ignore[assignment]
    webrtc_streamer = None  # type: ignore[assignment]
    _CV2_AVAILABLE = False
    _CV2_IMPORT_ERROR = _e

# =====================================================
# Mental Health Score Calculation
# =====================================================

def calculate_mental_health_score(emotions):

    weights = {
        "joy": 2,
        "neutral": 0,
        "sadness": -2,
        "anger": -1,
        "fear": -2
    }

    scores = [weights.get(e, 0) for e in emotions]

    if len(scores) == 0:
        return 0

    return sum(scores) / len(scores)


# Simple file-based user store for register/login
USERS_FILE = "data/users.csv"


def _ensure_data_dir():
    os.makedirs("data", exist_ok=True)


def load_users():
    _ensure_data_dir()
    if not os.path.exists(USERS_FILE):
        return pd.DataFrame(columns=["name", "code", "created_at"])
    try:
        # force string dtype so comparisons work even if numbers are stored
        return pd.read_csv(USERS_FILE, dtype={"name": str, "code": str})
    except Exception:
        return pd.DataFrame(columns=["name", "code", "created_at"])


def save_user(name: str, code: str) -> bool:
    # strip whitespace early to keep storage consistent
    name = name.strip()
    code = code.strip()
    df = load_users()
    if not df.empty and ((df["name"] == name) & (df["code"] == code)).any():
        return False
    new_row = pd.DataFrame(
        [{"name": name, "code": code, "created_at": datetime.utcnow().isoformat()}]
    )
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(USERS_FILE, index=False)
    return True


def validate_user(name: str, code: str) -> bool:
    # sanitize inputs to match storage
    name = name.strip()
    code = code.strip()
    df = load_users()
    if df.empty:
        return False
    # enforce dtype in case pandas inferred otherwise
    df["name"] = df["name"].astype(str)
    df["code"] = df["code"].astype(str)
    return ((df["name"] == name) & (df["code"] == code)).any()


# Load Whisper model once
@st.cache_resource
def load_model():
    return whisper.load_model("base")


model = load_model()

st.set_page_config(
    page_title="AI Mental Health Assistant",
    page_icon="🧠",
    layout="wide"
)


def apply_ui_theme():
    """Inject global CSS theme for premium aesthetics, glassmorphism, dynamic gradients, and animations.
    Called once at start of app behavior; adds colors and motion without changing logic."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

        /* Global font application */
        * {
            font-family: 'Poppins', sans-serif !important;
        }

        /* Animated gradient background applied at highest level */
        html, body, [data-testid="stAppViewContainer"] {
            background: linear-gradient(-45deg, #fbc2eb, #a6c1ee, #c2e9fb, #e0c3fc) !important;
            background-size: 400% 400% !important;
            animation: gradientBG 15s ease infinite !important;
            color: #1e293b;
        }

        @keyframes gradientBG {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        @keyframes fadeInPage {
            from { opacity: 0; filter: blur(5px); }
            to   { opacity: 1; filter: blur(0px); }
        }

        [data-testid="stAppViewContainer"] {
            animation: fadeInPage 1s ease-in-out forwards;
        }

        /* Premium Glassmorphism Cards */
        .mh-card, .mh-mode-card, .stAlert, .stMetric, .stChatMessage {
            background: rgba(255, 255, 255, 0.45) !important;
            backdrop-filter: blur(16px) saturate(180%) !important;
            -webkit-backdrop-filter: blur(16px) saturate(180%) !important;
            border: 1px solid rgba(255, 255, 255, 0.6) !important;
            border-radius: 20px !important;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15) !important;
            transition: transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.4s ease, background 0.4s ease !important;
        }
        
        .mh-card:hover, .mh-mode-card:hover {
            transform: translateY(-8px) scale(1.02);
            box-shadow: 0 16px 40px 0 rgba(31, 38, 135, 0.25) !important;
            background: rgba(255, 255, 255, 0.6) !important;
        }

        /* Stunning Premium Button Gradients */
        .stButton>button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            color: #ffffff !important;
            border-radius: 14px !important;
            border: 1px solid rgba(255,255,255,0.2) !important;
            padding: 0.7rem 1.8rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.5px;
            box-shadow: 0 4px 15px rgba(118, 75, 162, 0.4) !important;
            transition: all 0.3s ease !important;
            position: relative;
            overflow: hidden;
        }
        
        /* Button Glow & Scale on hover */
        .stButton>button:hover {
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%) !important;
            transform: translateY(-3px) scale(1.05) !important;
            box-shadow: 0 8px 25px rgba(118, 75, 162, 0.6) !important;
        }

        .stButton>button::after {
            content: '';
            position: absolute;
            top: 0; left: -100%;
            width: 50%; height: 100%;
            background: linear-gradient(to right, rgba(255,255,255,0) 0%, rgba(255,255,255,0.3) 50%, rgba(255,255,255,0) 100%);
            transform: skewX(-25deg);
            animation: ripple 3s infinite;
        }
        
        @keyframes ripple {
            0% { left: -100%; }
            50% { left: 200%; }
            100% { left: 200%; }
        }

        /* Enhanced Sidebar Glassmorphism */
        [data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.35) !important;
            backdrop-filter: blur(20px) saturate(160%) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.5) !important;
            border-radius: 0 24px 24px 0 !important;
            padding: 2rem 1rem !important;
            box-shadow: 5px 0 20px rgba(0,0,0,0.05) !important;
        }
        
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: #1e293b !important;
        }

        /* Smooth Header fade in & blur */
        [data-testid="stHeader"] {
            animation: slideDown 0.8s cubic-bezier(0.165, 0.84, 0.44, 1);
            background: rgba(255, 255, 255, 0.2) !important;
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(255,255,255,0.4);
        }
        @keyframes slideDown {
            from { transform: translateY(-100%); opacity: 0; }
            to   { transform: translateY(0); opacity: 1; }
        }

        /* Glowing Floating Orbs (Shapes) */
        .bg-shape {
            position: absolute;
            border-radius: 50%;
            filter: blur(40px);
            opacity: 0.6;
            animation: floatOrb 12s ease-in-out infinite alternate;
            z-index: -1;
        }
        .bg-shape.small { width: 150px; height: 150px; background: #ff9a9e; }
        .bg-shape.medium { width: 250px; height: 250px; background: #a1c4fd; }
        .bg-shape.large { width: 350px; height: 350px; background: #e0c3fc; }

        @keyframes floatOrb {
            0% { transform: translateY(0) scale(1) translateX(0); }
            50% { transform: translateY(-40px) scale(1.1) translateX(20px); }
            100% { transform: translateY(20px) scale(0.9) translateX(-20px); }
        }
        
        /* Typography Polish */
        h1, h2, h3, h4, .stMarkdown p {
            color: #1e293b !important;
        }
        h1 {
            font-weight: 700 !important;
            background: -webkit-linear-gradient(45deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# call the theme injection early
apply_ui_theme()

# add decorative floating shapes via HTML marker—these sit behind content
st.markdown(
    """
    <div style="position:fixed; top:0; left:0; width:100%; height:100%; pointer-events:none; overflow:hidden; z-index:-1;">
        <div class="bg-shape small" style="top:15%; left:5%; animation-delay:0s"></div>
        <div class="bg-shape medium" style="top:55%; left:75%; animation-delay:2s"></div>
        <div class="bg-shape large" style="top:35%; left:35%; animation-delay:4s"></div>
        <div class="bg-shape small" style="top:80%; left:20%; animation-delay:6s; background: #fecfef;"></div>
    </div>
    """,
    unsafe_allow_html=True,
)


def set_custom_styles():
    st.markdown(
        """
        <style>
        /* Clean neutral background */
        [data-testid="stAppViewContainer"], .stApp {
            /* keep container transparent so theme gradient is visible */
            background: transparent !important;
            color: #1e293b;
            min-height: 100vh;
        }

        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 3rem;
            max-width: 1000px;
        }

        /* Text styling updates */
        label, .stMarkdown { color: #334155 !important; font-size: 1.05rem !important; }

        /* Fancy secondary secondary buttons */
        .stButton > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.3) !important;
            backdrop-filter: blur(10px);
            color: #334155 !important;
            border: 1px solid rgba(255,255,255,0.6) !important;
            border-radius: 14px !important;
            padding: 0.7rem 1.8rem !important;
            font-weight: 600 !important;
            transition: all 0.3s ease !important;
        }

        .stButton > button[kind="secondary"]:hover {
            background: rgba(255, 255, 255, 0.6) !important;
            transform: translateY(-2px) scale(1.02);
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        }

        /* Sidebar inner wrapper */
        [data-testid="stSidebar"] > div:first-child {
            background: transparent !important;
            border: none;
        }

        /* Glassmorphism Chat Messages */
        [data-testid="stChatMessage"] {
            background: rgba(255, 255, 255, 0.6) !important;
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            border: 1px solid rgba(255, 255, 255, 0.8);
            box-shadow: 0 4px 15px rgba(0,0,0,0.03);
            margin-bottom: 1rem;
            animation: fadeIn 0.4s ease forwards;
        }

        [data-testid="stChatMessage"]:hover {
            background: rgba(255, 255, 255, 0.8) !important;
            box-shadow: 0 6px 20px rgba(0,0,0,0.06);
            transform: translateX(4px);
            transition: all 0.3s ease !important;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.5) !important;
            backdrop-filter: blur(10px);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.7);
            padding: 1.2rem;
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
            transition: transform 0.3s ease;
        }
        
        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 24px rgba(0,0,0,0.1);
        }

        /* Cards defined in previous apply context, but overriding here */
        .mh-card {
            padding: 2rem;
            margin-bottom: 2rem;
            animation: slideUpFade 0.6s cubic-bezier(0.165, 0.84, 0.44, 1) forwards;
        }

        .mh-mode-card {
            padding: 2rem 1.5rem;
            animation: slideUpFade 0.6s cubic-bezier(0.165, 0.84, 0.44, 1) forwards;
            cursor: pointer;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .mh-mode-label { color: #1e293b !important; font-weight: 700; font-size: 1.25rem; }
        .mh-mode-description { color: #475569 !important; font-size: 1rem; line-height: 1.5; }

        [data-testid="stCameraInput"] {
            background: rgba(255, 255, 255, 0.4) !important;
            backdrop-filter: blur(10px);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.6);
            padding: 1rem;
            box-shadow: inset 0 2px 10px rgba(0,0,0,0.02);
        }

        .stAlert {
            background: rgba(255, 255, 255, 0.6) !important;
            backdrop-filter: blur(12px);
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.8);
            border-left: 5px solid #667eea !important;
            color: #1e293b !important;
            font-weight: 500;
        }

        hr {
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(0,0,0,0.1), transparent);
            margin: 2rem 0;
        }

        /* High quality enter animations */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes slideUpFade {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        /* Magic Input text inputs styling */
        .stTextInput input, .stTextArea textarea {
            background: rgba(255, 255, 255, 0.5) !important;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.8) !important;
            border-radius: 12px !important;
            color: #1e293b !important;
            padding: 0.75rem 1rem !important;
            box-shadow: inset 0 2px 5px rgba(0,0,0,0.02);
            transition: all 0.3s ease;
        }
        
        .stTextInput input:focus, .stTextArea textarea:focus {
            background: rgba(255, 255, 255, 0.8) !important;
            border-color: #667eea !important;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.3), inset 0 2px 5px rgba(0,0,0,0.02);
        }
        </style>
        <!-- include lottie player library for animations -->
        <script src="https://unpkg.com/@lottiefiles/lottie-player@latest/dist/lottie-player.js"></script>
        """,
        unsafe_allow_html=True,
    )


set_custom_styles()


def render_nav_bar():
    """Top navigation bar - glassmorphism style"""
    st.markdown(
        """
        <div style="
            position: fixed; top: 0; left: 0; right: 0; z-index: 999;
            background: rgba(255,255,255,0.3);
            backdrop-filter: blur(20px) saturate(180%);
            -webkit-backdrop-filter: blur(20px) saturate(180%);
            border-bottom: 1px solid rgba(255,255,255,0.5);
            padding: 0.8rem 2rem;
            display: flex; justify-content: flex-end; gap: 2rem;
            font-family: 'Poppins', sans-serif; font-size: 0.95rem; font-weight: 600;
            animation: slideDown 0.8s cubic-bezier(0.165, 0.84, 0.44, 1);
            box-shadow: 0 4px 20px rgba(0,0,0,0.05);
        ">
            <a href="#" style="color: #334155; text-decoration: none;">HOME</a>
            <a href="#" style="color: #334155; text-decoration: none;">ABOUT</a>
            <a href="#" style="color: #334155; text-decoration: none;">SERVICE</a>
            <a href="#" style="color: #334155; text-decoration: none;">CONTACT</a>
            <a href="#" style="color: #334155; text-decoration: none; font-weight: 600;">LOGIN</a>
        </div>
        <div style="height: 48px;"></div>
        """,
        unsafe_allow_html=True,
    )


def render_login():
    render_nav_bar()

    st.markdown(
        """
        <style>
        .mh-login-wrapper { max-width: 400px; margin: 3rem auto 3rem; animation: slideUpFade 0.8s ease forwards; }
        .mh-login-card {
            padding: 2.5rem 2rem;
            border-radius: 24px;
            background: rgba(255, 255, 255, 0.6);
            backdrop-filter: blur(20px) saturate(200%);
            -webkit-backdrop-filter: blur(20px) saturate(200%);
            border: 1px solid rgba(255, 255, 255, 0.8);
            box-shadow: 0 16px 40px rgba(0,0,0,0.1);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        .mh-login-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 50px rgba(0,0,0,0.15);
        }
        .mh-login-title {
            font-size: 1.8rem; font-weight: 800; color: #1e293b;
            text-align: center; margin-bottom: 1.5rem;
            background: -webkit-linear-gradient(45deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .mh-input-bubble {
            background: rgba(255,255,255,0.4);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.6);
            border-radius: 16px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: inset 0 2px 10px rgba(0,0,0,0.02);
        }
        .mh-input-bubble input {
            max-width: 100% !important;
            width: 100% !important;
            background: rgba(255,255,255,0.7) !important;
            color: #1e293b !important;
            border: 1px solid rgba(255,255,255,0.9) !important;
            border-radius: 12px !important;
            padding: 0.8rem 1rem !important;
            transition: all 0.3s ease;
        }
        .mh-input-bubble input:focus {
            border-color: #667eea !important;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.3) !important;
            background: rgba(255,255,255,0.9) !important;
        }
        .mh-input-bubble label { color: #475569 !important; font-weight: 600 !important; font-size: 0.95rem; margin-bottom: 0.5rem; }
        .mh-input-bubble input::placeholder { color: #94a3b8 !important; }
        .mh-login-switch {
            text-align: center; margin-top: 1.5rem; font-size: 0.95rem; font-weight: 500;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "auth_tab" not in st.session_state:
        st.session_state["auth_tab"] = "login"

    if st.session_state["auth_tab"] == "login":
        # Removed unclosed login wrappers that rendered as empty bubbles
        st.markdown('<div class="mh-login-title">LOGIN</div>', unsafe_allow_html=True)

        _, col, _ = st.columns([1, 2, 1])
        with col:
            # Removed empty input bubble div
            login_name = st.text_input("Name", placeholder="Name", key="login_name")
            login_code = st.text_input("Password", placeholder="Password", type="password", key="login_code")
            # Removed outer unclosed div
            login_clicked = st.button("Login", type="primary", use_container_width=True, key="login_btn")

            st.markdown('<div class="mh-login-switch">Don\'t have an Account?</div>', unsafe_allow_html=True)
            if st.button("Register", key="go_register", type="secondary", use_container_width=True):
                st.session_state["auth_tab"] = "register"
                st.rerun()

        if login_clicked:
            if not login_name.strip() or not login_code.strip():
                st.warning("Please enter both name and password.")
            elif validate_user(login_name.strip(), login_code.strip()):
                st.success("Welcome back!")
                st.session_state["authenticated"] = True
                st.session_state["user_name"] = login_name.strip()
                st.rerun()
            else:
                st.error("No matching user found. Please register first.")
        # Removed unclosed outer div tags
    else:
        # Removed unclosed login wrappers that rendered as empty bubbles
        st.markdown('<div class="mh-login-title">REGISTER</div>', unsafe_allow_html=True)

        _, col, _ = st.columns([1, 2, 1])
        with col:
            # Removed unclosed input bubble
            reg_name = st.text_input("Name", placeholder="Name", key="reg_name")
            reg_code = st.text_input("Create access code", placeholder="Password", type="password", key="reg_code")
            # Removed closing div
            register_clicked = st.button("Register", type="primary", use_container_width=True, key="register_btn")

            st.markdown('<div class="mh-login-switch">Already have an Account?</div>', unsafe_allow_html=True)
            if st.button("Login", key="go_login", type="secondary", use_container_width=True):
                st.session_state["auth_tab"] = "login"
                st.rerun()

        if register_clicked:
            if not reg_name.strip() or not reg_code.strip():
                st.warning("Please enter both name and access code.")
            else:
                created = save_user(reg_name.strip(), reg_code.strip())
                if not created:
                    st.info("You are already registered. Please use the Login tab.")
                else:
                    st.success("Registered successfully. You may now log in using the same credentials.")
                    # switch back to login tab so the user can sign in manually
                    st.session_state["auth_tab"] = "login"
                    # clear inputs to avoid confusion
                    st.session_state.pop("reg_name", None)
                    st.session_state.pop("reg_code", None)
                    st.rerun()
        # Removed closing tags


if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    render_login()
    st.stop()

# Track which mode/page the user is on after login
if "interaction_mode" not in st.session_state:
    st.session_state["interaction_mode"] = "menu"  # menu | text | voice | camera

# Simple user badge + logout in sidebar
with st.sidebar:
    st.markdown("### Profile")
    st.write(st.session_state.get("user_name", "Guest"))
    if st.button("Log out"):
        st.session_state["authenticated"] = False
        st.session_state["interaction_mode"] = "menu"
        st.session_state["auth_tab"] = "login"
        st.rerun()


def go_back_to_menu():
    st.session_state["interaction_mode"] = "menu"
    st.rerun()


def render_voice_page():
    render_nav_bar()
    st.title("🎤 Voice check‑in")
    st.write("Record a short message and let the assistant listen to how you feel.")
    # Removed empty mh-card

    audio = mic_recorder(
        start_prompt="Start recording",
        stop_prompt="Stop recording",
        just_once=True,
        key="voice_recorder"
    )

    if audio:
        audio_bytes = audio["bytes"]
        st.audio(audio_bytes)

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as f:
                f.write(audio_bytes)
                audio_path = f.name

            result = model.transcribe(audio_path)
            text = result["text"]

            st.write("You said:", text)

            response, emotion = generate_response(text)

            st.write("Detected Emotion:", emotion)
            st.write("Bot:", response)

        except Exception as e:
            st.error("Could not process voice input")
            st.write(e)
    # Removed closing tag

    if st.button("⬅ Back to mode selection"):
        go_back_to_menu()


def render_camera_page():
    render_nav_bar()
    st.title("📷 Face emotion check")
    st.write("Capture a photo and (when available) let the system estimate your facial emotion.")
    # Removed unclosed mh-card

    camera_image = st.camera_input("Take a photo")

    if "face_emotion" not in st.session_state:
        st.session_state["face_emotion"] = "No emotion detected yet"

    if camera_image is not None:
        if _CV2_AVAILABLE and cv2 is not None and DeepFace is not None:

            file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)

            try:
                result = DeepFace.analyze(
                    img,
                    actions=['emotion'],
                    detector_backend='opencv',
                    enforce_detection=False
                )

                emotion = result[0]["dominant_emotion"]

                st.session_state["face_emotion"] = emotion

            except Exception as e:
                st.error("Emotion detection failed")
                st.write(e)
        else:
            st.info(
                "Camera capture is available, but emotion analysis is disabled "
                "because OpenCV/DeepFace are not correctly installed in this environment."
            )

    st.success(f"Detected Emotion: {st.session_state['face_emotion']}")
    # Removed closing div

    if st.button("⬅ Back to mode selection"):
        go_back_to_menu()


def render_text_page():
    render_nav_bar()
    st.title("💬 Text chat")
    st.write("Type freely about how you feel and receive supportive responses.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    user_input = st.chat_input("Tell me how you feel...")

    if user_input:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        response, emotion = generate_response(user_input)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])

    if st.button("⬅ Back to mode selection"):
        go_back_to_menu()


def render_mode_menu():
    render_nav_bar()
    # small looping animation to make the landing page lively
    st.markdown(
        """
        <div style="text-align:center; margin-top:1rem;">
            <lottie-player src="https://assets10.lottiefiles.com/packages/lf20_jgmnwrah.json" 
                           background="transparent" speed="1" 
                           style="width: 150px; height: 150px; margin:auto;" 
                           loop autoplay>
            </lottie-player>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.title(f"🧠 Welcome, {st.session_state.get('user_name', 'friend')}")
    st.write("Choose how you’d like to talk with your assistant today.")

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown(
            """
            <div class="mh-mode-card">
              <div class="mh-mode-label">💬 Text chat</div>
              <div class="mh-mode-description">Type messages, reflect on your mood, and get supportive responses.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open text chat", key="open_text", use_container_width=True):
            st.session_state["interaction_mode"] = "text"
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="mh-mode-card">
              <div class="mh-mode-label">🎤 Voice</div>
              <div class="mh-mode-description">Speak out loud and let the AI listen and respond to you.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open voice mode", key="open_voice", use_container_width=True):
            st.session_state["interaction_mode"] = "voice"
            st.rerun()

    with col3:
        st.markdown(
            """
            <div class="mh-mode-card">
              <div class="mh-mode-label">📷 Camera</div>
              <div class="mh-mode-description">Capture a snapshot and (when available) estimate your facial emotion.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open camera mode", key="open_camera", use_container_width=True):
            st.session_state["interaction_mode"] = "camera"
            st.rerun()


mode = st.session_state["interaction_mode"]

if mode == "text":
    render_text_page()
elif mode == "voice":
    render_voice_page()
elif mode == "camera":
    render_camera_page()
else:
    render_mode_menu()


# =====================================================
# 📊 SIDEBAR ANALYSIS
# =====================================================


st.sidebar.title("Emotion Analysis")

try:

    df = pd.read_csv("data/chat_memory.csv")

    st.sidebar.subheader("Mood Distribution")

    mood_counts = df["emotion"].value_counts()

    st.sidebar.bar_chart(mood_counts)

    st.sidebar.subheader("Recent Conversations")

    st.sidebar.dataframe(df.tail(5))


    # =====================================================
    # 🧠 Overall Mental Health Analysis
    # =====================================================

    recent_emotions = df["emotion"].tail(20).tolist()

    mental_score = calculate_mental_health_score(recent_emotions)

    st.sidebar.subheader("Mental Health Score")

    st.sidebar.metric("Score", round(mental_score, 2))


    if mental_score < -1.5:

        st.sidebar.error(
            "Your emotional trend suggests high stress or sadness."
        )

        st.sidebar.info(
            "Consider speaking with a psychologist or counselor."
        )

    elif mental_score < -0.5:

        st.sidebar.warning(
            "Some negative emotional patterns detected recently."
        )

        st.sidebar.write(
            "Try relaxation, talking with friends, or taking a break."
        )

    else:

        st.sidebar.success("Your emotional trend looks stable.")


except:
    st.sidebar.write("No chat history yet.")