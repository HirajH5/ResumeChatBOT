import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from backend.rag_engine import build_rag_chain

st.set_page_config(page_title="Resume ANAlyZZZERR", layout="centered")

# --- Dark Mode & Dual-Tone Ambient Glow CSS ---
st.markdown(
    """
    <style>
    /* 1. Near-black background for main app, header, and bottom dock */
    .stApp,
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: #0b0c10 !important;
        color: #f1f3f5 !important;
    }

    /* Dark sleek sidebar */
    [data-testid="stSidebar"] {
        background-color: #101218 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    [data-testid="stSidebar"] * {
        color: #e2e6ed !important;
    }

    /* 2. Minimal Dark-Mode Header */
    .hero-wrapper {
        text-align: center;
        padding: 1rem 0 1.25rem 0;
        margin-bottom: 0.75rem;
    }

    .hero-title {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        background: linear-gradient(90deg, #ff7a45 0%, #ffffff 48%, #4d94ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.2;
    }

    .hero-subtitle {
        font-size: 0.9rem;
        font-weight: 500;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #8a8f98;
        margin-top: 0.35rem;
    }

    /* 3. Chat Message Cards */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #13151d !important;
        border: 1px solid rgba(77, 148, 255, 0.22);
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #181a24 !important;
        border: 1px solid rgba(255, 110, 60, 0.22);
        border-radius: 16px;
        padding: 0.95rem 1.25rem;
        margin-bottom: 0.85rem;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3 {
        color: #f1f3f5 !important;
    }

    /* 4. Glowing Red/Orange + Blue Prompt Bar (st.chat_input) */
    [data-testid="stChatInput"] {
        background: transparent !important;
        padding-top: 0.5rem;
        padding-bottom: 1rem;
    }

    [data-testid="stChatInput"] > div {
        background:
            linear-gradient(#121318, #121318) padding-box,
            linear-gradient(
                125deg,
                rgba(255, 95, 45, 0.85) 0%,
                rgba(255, 255, 255, 0.08) 48%,
                rgba(45, 130, 255, 0.9) 100%
            ) border-box !important;
        border: 1.5px solid transparent !important;
        border-radius: 18px !important;
        box-shadow:
            -18px -4px 45px -10px rgba(255, 85, 35, 0.40),
             18px  6px 45px -10px rgba(40, 125, 255, 0.45),
             0px  10px 28px rgba(0, 0, 0, 0.70) !important;
        transition: box-shadow 0.3s ease !important;
    }

    [data-testid="stChatInput"] > div:focus-within {
        box-shadow:
            -24px -4px 55px -8px rgba(255, 85, 35, 0.60),
             24px  6px 55px -8px rgba(40, 125, 255, 0.65),
             0px  12px 32px rgba(0, 0, 0, 0.80) !important;
    }

    /* Crisp White Input & Placeholder Text (including when disabled) */
    [data-testid="stChatInputTextArea"],
    [data-testid="stChatInputTextArea"]:disabled {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        background-color: transparent !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInputTextArea"]::placeholder,
    [data-testid="stChatInputTextArea"]:disabled::placeholder {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 0.9 !important;
    }

    /* Send button inside chat input */
    [data-testid="stChatInputSubmitButton"] {
        background-color: #1c1f29 !important;
        color: #ffffff !important;
        border-radius: 50% !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
    }

    [data-testid="stChatInputSubmitButton"]:hover {
        background-color: #272b38 !important;
        border-color: rgba(77, 148, 255, 0.5) !important;
    }
    /* 5. Alert Box (st.info / st.success) Matched to Glowing Dark Box + Neon Orange Text */
    [data-testid="stAlert"] {
        background: transparent !important;
    }

    [data-testid="stAlertContainer"],
    [data-testid="stAlert"] [role="alert"] {
        background:
            linear-gradient(#121318, #121318) padding-box,
            linear-gradient(
                125deg,
                rgba(255, 95, 45, 0.85) 0%,
                rgba(255, 255, 255, 0.08) 48%,
                rgba(45, 130, 255, 0.9) 100%
            ) border-box !important;
        border: 1.5px solid transparent !important;
        border-radius: 18px !important;
        box-shadow:
            -18px -4px 45px -10px rgba(255, 85, 35, 0.40),
             18px  6px 45px -10px rgba(40, 125, 255, 0.45),
             0px  10px 28px rgba(0, 0, 0, 0.70) !important;
    }

    [data-testid="stAlertContainer"] div,
    [data-testid="stAlert"] [role="alert"] div {
        background-color: transparent !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
        color: #FF5F1F !important; /* Neon orange */
        font-weight: 500 !important;
    }

    [data-testid="stAlert"] svg {
        fill: #FF5F1F !important;
        color: #FF5F1F !important;
    }

    /* 6. Dark-Themed Sidebar File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #161822 !important;
        border: 1.5px dashed rgba(255, 95, 31, 0.45) !important;
        border-radius: 14px !important;
        color: #e2e6ed !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(77, 148, 255, 0.75) !important;
        background-color: #1a1d2a !important;
    }

    /* "200MB per file • PDF" & drag-and-drop instructions */
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #9aa0aa !important;
    }

    /* Upload / Browse files button inside the dropzone */
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1f2330 !important;
        color: #f1f3f5 !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 10px !important;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #2a2f40 !important;
        border-color: #FF5F1F !important;
        color: #FF5F1F !important;
    }
    </style>

    <div class="hero-wrapper">
        <div class="hero-title">RESUME ANALYZER</div>
        <div class="hero-subtitle">AI Q&amp;A Chatbot</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "resume_digest" not in st.session_state:
    st.session_state.resume_digest = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

if uploaded_file is None:
    st.session_state.rag_chain = None
    st.session_state.resume_digest = None
    st.session_state.messages = []
    st.info("Upload a resume PDF in the sidebar to start.")
else:
    file_bytes = uploaded_file.getvalue()
    resume_digest = hashlib.sha256(file_bytes).hexdigest()

    if resume_digest != st.session_state.resume_digest:
        st.session_state.rag_chain = None
        st.session_state.messages = []
        st.session_state.resume_digest = None
        temp_path = None
        try:
            with st.spinner("Analyzing resume..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(file_bytes)
                    temp_path = temp_file.name
                new_chain = build_rag_chain(temp_path)
        finally:
            if temp_path is not None:
                Path(temp_path).unlink(missing_ok=True)

        st.session_state.rag_chain = new_chain
        st.session_state.resume_digest = resume_digest

    if st.session_state.rag_chain is not None:
        st.success("Resume analyzed and ready.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input(
    "How can I help you?",
    disabled=st.session_state.rag_chain is None,
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Finding an answer..."):
        answer = st.session_state.rag_chain.invoke(prompt)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)