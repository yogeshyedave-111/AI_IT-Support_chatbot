
import streamlit as st
import sounddevice as sd
import numpy as np
import asyncio
import edge_tts
import tempfile
import os

from faster_whisper import WhisperModel
from openai_graph import it_support_graph


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="IT Support AI",
    page_icon="💻",
    layout="wide"
)


# --------------------------------------------------
# INITIALIZE CHAT HISTORY
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #080d1c, #10152c, #17132e);
    color: #ffffff;
}

/* Main content width */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */
.hero {
    text-align: center;
    padding: 25px 10px 30px 10px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 750;
    color: #ffffff;
    margin-bottom: 8px;
}

.hero p {
    color: #a7b0cc;
    font-size: 16px;
}

/* Microphone area */
.mic-container {
    text-align: center;
    padding: 25px;
    margin: 15px auto;
}

.mic-circle {
    width: 120px;
    height: 120px;
    border-radius: 50%;
    margin: auto;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 48px;
    background: linear-gradient(135deg, #6138d8, #a855f7);
    box-shadow: 0 0 25px #813cf477,
                0 0 60px #813cf433;
}

.mic-label {
    color: #c4b5fd;
    font-size: 14px;
    margin-top: 18px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7138df, #a044f4);
    color: #ffffff !important;
    border: none;
    border-radius: 12px;
    padding: 12px 20px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #8b5cf6, #c084fc);
    color: #ffffff !important;
    border: none;
    box-shadow: 0 0 18px #9333ea66;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #171d35;
    border: 1px solid #303957;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

/* Input */
[data-testid="stChatInput"] {
    border-radius: 15px;
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background: #0c1225;
    border-right: 1px solid #252d48;
}

/* Sidebar headings and text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}

/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #CBD5E1 !important;
}

/* Sidebar selectbox text */
[data-testid="stSidebar"] [data-baseweb="select"] {
    color: #F8FAFC !important;
}

/* Sidebar information box */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    color: #F8FAFC !important;
}

/* Status text */
.status-text {
    text-align: center;
    color: #9ca3c7;
    font-size: 14px;
    padding: 10px;
}

/* Divider */
hr {
    border-color: #303957;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

MICROPHONE_DEVICE = 1
SAMPLE_RATE = 16000
RECORD_SECONDS = 11


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 💻 IT Support AI")

    st.caption("Your personal IT support assistant")

    st.divider()

    st.markdown("### ⚙️ Voice Settings")

    voice_mode = st.selectbox(
        "Select voice language",
        ["Auto detect", "English", "Hindi"]
    )

    st.info(
        f"Recording duration: {RECORD_SECONDS} seconds"
    )

    st.divider()

    st.markdown("### 🛠️ Supported Features")

    st.markdown("""
    - 🎙️ Voice input
    - 💬 Text chat
    - 🇬🇧 English support
    - 🇮🇳 Hindi support
    - 🔊 AI voice responses
    """)

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>✨ IT Support Assistant</h1>
    <p>Your intelligent AI assistant for IT troubleshooting</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MICROPHONE VISUAL
# --------------------------------------------------

st.markdown("""
<div class="mic-container">
    <div class="mic-circle">🎙️</div>
    <div class="mic-label">
        Speak naturally. Your AI assistant is ready to help.
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD WHISPER MODEL
# --------------------------------------------------

@st.cache_resource
def load_whisper_model():

    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


# --------------------------------------------------
# GENERATE SPEECH USING EDGE TTS
# --------------------------------------------------

async def generate_speech(text, voice):

    with tempfile.NamedTemporaryFile(
        suffix=".mp3",
        delete=False
    ) as audio_file:

        audio_path = audio_file.name

    try:

        communicate = edge_tts.Communicate(
            text,
            voice
        )

        await communicate.save(audio_path)

        with open(audio_path, "rb") as file:
            audio_bytes = file.read()

        return audio_bytes

    finally:

        if os.path.exists(audio_path):
            os.remove(audio_path)


# --------------------------------------------------
# PROCESS QUESTION USING LANGGRAPH
# --------------------------------------------------

def process_question(question, language="en"):

    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    try:

        with st.spinner("🤖 AI is thinking..."):

            result = it_support_graph.invoke({
                "user_question": question,
                "chat_history": st.session_state.chat_history[:-1]
            })

        answer = result["response"]

    except Exception as e:

        answer = f"An error occurred: {e}"

    # Choose the response voice

    is_hindi = (
        voice_mode == "Hindi"
        or (
            voice_mode == "Auto detect"
            and (
                any("\u0900" <= char <= "\u097F" for char in answer)
                or language == "hi"
            )
        )
    )

    if voice_mode == "English":
        is_hindi = False

    voice = (
        "hi-IN-SwaraNeural"
        if is_hindi
        else "en-IN-NeerjaNeural"
    )

    # Display AI response

    with st.chat_message("assistant"):

        st.write(answer)

        if not answer.startswith("An error occurred:"):

            try:

                with st.spinner("🔊 Preparing voice response..."):

                    audio_bytes = asyncio.run(
                        generate_speech(answer, voice)
                    )

                st.audio(
                    audio_bytes,
                    format="audio/mp3"
                )

            except Exception as e:

                st.warning(
                    f"Text-to-Speech error: {e}"
                )

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer
    })


# --------------------------------------------------
# DISPLAY PREVIOUS CONVERSATION
# --------------------------------------------------

st.markdown("### 💬 Conversation")

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# --------------------------------------------------
# VOICE INPUT
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="status-text">🎤 VOICE INPUT</div>',
    unsafe_allow_html=True
)

if st.button(
    "🎙️ Start Voice Input (11 Seconds)",
    use_container_width=True
):

    try:

        with st.spinner("🔴 Listening... Please speak now"):

            audio = sd.rec(
                int(RECORD_SECONDS * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=MICROPHONE_DEVICE
            )

            sd.wait()

        with st.spinner("🔄 Converting speech into text..."):

            model = load_whisper_model()

            segments, info = model.transcribe(
                audio.flatten(),
                beam_size=5,
                vad_filter=True
            )

            recognized_text = " ".join(
                segment.text.strip()
                for segment in segments
            ).strip()

        if recognized_text:

            st.success(
                f"Detected language: {info.language}"
            )

            st.write(
                f"Recognized text: {recognized_text}"
            )

            process_question(
                recognized_text,
                language=info.language
            )

        else:

            st.warning(
                "No speech detected. Please try again."
            )

    except Exception as e:

        st.error(
            f"Voice input error: {e}"
        )


# --------------------------------------------------
# TEXT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask your IT question here..."
)

if question:

    typed_language = (
        "hi"
        if any("\u0900" <= char <= "\u097F" for char in question)
        else "en"
    )

    process_question(
        question,
        language=typed_language
    )
