####################################################################
#                         import
####################################################################

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os, glob, json, re
import html
from datetime import datetime
from pathlib import Path

# Google Gemini is the only LLM / embeddings provider
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# langchain prompts, memory, chains...
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

# document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    Docx2txtLoader,
)

# text_splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import chroma as the vector store
from langchain_chroma import Chroma

# Import streamlit
import streamlit as st

####################################################################
#              Config: LLM, embeddings, assistant language,...
####################################################################
LLM_PROVIDER = "Google"
GOOGLE_MODELS = ["gemini-3.5-flash", "gemini-3.1-pro-preview"]
EMBEDDING_MODEL = "gemini-embedding-001"
RETRIEVER_TYPE = "Similarity search"
RETRIEVER_K = 6
STORE_METADATA_FILE = "rag_store.json"

dict_welcome_message = {
    "english": "How can I assist you today?",
    "french": "Comment puis-je vous aider aujourd’hui ?",
    "spanish": "¿Cómo puedo ayudarle hoy?",
    "german": "Wie kann ich Ihnen heute helfen?",
    "russian": "Чем я могу помочь вам сегодня?",
    "chinese": "我今天能帮你什么？",
    "arabic": "كيف يمكنني مساعدتك اليوم؟",
    "portuguese": "Como posso ajudá-lo hoje?",
    "italian": "Come posso assistervi oggi?",
    "Japanese": "今日はどのようなご用件でしょうか?",
}

TMP_DIR = Path(__file__).resolve().parent.joinpath("data", "tmp")
LOCAL_VECTOR_STORE_DIR = (
    Path(__file__).resolve().parent.joinpath("data", "vector_stores")
)
TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

####################################################################
#                 UI: theme, icons and layout helpers
####################################################################
_SVG = '<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>'


def _icon(paths, size=18):
    return _SVG.format(size=size, paths=paths)


_SPARK_PATHS = '<path d="M12 3l1.9 4.6 4.6 1.9-4.6 1.9L12 16l-1.9-4.6-4.6-1.9 4.6-1.9z"/><path d="M19 15l.8 2.2 2.2.8-2.2.8L19 21l-.8-2.2-2.2-.8 2.2-.8z"/>'
_CHAT_PATHS = '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>'
ICON_SPARK = _icon(_SPARK_PATHS)
ICON_CHAT_SMALL = _icon(_CHAT_PATHS, 14)
ICON_BOLT = _icon('<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>')
ICON_CPU = _icon(
    '<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9.5 9.5h5v5h-5z"/>'
    '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>'
)
ICON_LAYERS = _icon('<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>')
ICON_SEARCH = _icon('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>')
ICON_GLOBE = _icon(
    '<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/>'
    '<path d="M12 3a14 14 0 0 1 0 18a14 14 0 0 1 0-18z"/>'
)
ICON_DATABASE = _icon(
    '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
    '<path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>'
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap');

:root {
    --rag-ink: #1B1B1D;
    --rag-muted: #8A8A90;
    --rag-surface: #E6E6E6;
    --rag-card: #FFFFFF;
    --rag-accent: #E85D3A;
    --rag-accent-dark: #D14C2B;
    --rag-shadow: 0 1px 2px rgba(0, 0, 0, 0.04), 0 10px 28px rgba(0, 0, 0, 0.06);
}

/* ---------- Typography ---------- */
.stApp, .stApp :is(p, label, li, input, textarea, button, h1, h2, h3, h4),
[data-testid="stMarkdownContainer"] {
    font-family: 'Manrope', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* ---------- Frame: grey backdrop, floating sidebar and frosted canvas ---------- */
.stApp { background: radial-gradient(120% 90% at 50% 0%, #DCDCDC 0%, #B8B8B8 55%, #8C8C8C 100%); }
[data-testid="stAppViewContainer"] { background: transparent; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { padding: 30px 40px 0 36px; }
footer { visibility: hidden; }

.stMain {
    flex: 1 1 0; min-width: 0; width: auto !important;
    margin: 18px 18px 18px 18px;
    height: calc(100% - 36px);
    background: linear-gradient(165deg, #F7F7F7 0%, #ECECEC 100%);
    border: 1.5px solid rgba(255, 255, 255, 0.85);
    border-radius: 34px;
    box-shadow: 0 30px 60px rgba(0, 0, 0, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.9);
}
[data-testid="stMainBlockContainer"] { max-width: 1440px; padding: 2.6rem 2.6rem 2.4rem; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: transparent !important; border: none !important; box-shadow: none !important; }
section[data-testid="stSidebar"][aria-expanded="true"] { min-width: 300px !important; }
[data-testid="stSidebarContent"] {
    margin: 18px 0 18px 18px;
    width: calc(100% - 18px);
    height: calc(100% - 36px);
    background: linear-gradient(180deg, #5E5E5E 0%, #474747 45%, #363637 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 30px;
    box-shadow: 0 24px 50px rgba(0, 0, 0, 0.25);
}
section[data-testid="stSidebar"] :is(p, label, li, small, h1, h2, h3, h4) { color: #F2F2F3; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: rgba(255, 255, 255, 0.55); }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: 0.8rem; font-weight: 500; }
section[data-testid="stSidebar"] a { color: #FFB39E !important; text-decoration: none; }
section[data-testid="stSidebar"] a:hover { text-decoration: underline; }

.rag-brand { display: flex; align-items: center; gap: 0.75rem; padding: 0.2rem 0.2rem 0.4rem; }
.rag-nav-dot {
    width: 38px; height: 38px; border-radius: 50%; flex: none;
    display: grid; place-items: center; color: #F2F2F3; background: rgba(255, 255, 255, 0.12);
}
.rag-nav-dot.active { background: #F4F4F4; color: var(--rag-accent); box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25); }
.rag-brand-name { color: #FFFFFF; font-weight: 600; font-size: 0.98rem; line-height: 1.25; }
.rag-brand-tag { color: rgba(255, 255, 255, 0.5); font-size: 0.74rem; }
.rag-side-title {
    display: flex; align-items: center; gap: 0.65rem; margin: 1.3rem 0 0.55rem 0.2rem;
    font-size: 0.84rem; font-weight: 500; color: rgba(255, 255, 255, 0.62);
}
.rag-side-title .rag-nav-dot { width: 30px; height: 30px; }
.rag-side-title .rag-nav-dot svg { width: 15px; height: 15px; }

section[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.25rem; width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] > label {
    width: 100%; margin: 0; padding: 0.55rem 0.7rem; border-radius: 18px; transition: background 0.15s ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: rgba(255, 255, 255, 0.05); }
section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) { background: rgba(255, 255, 255, 0.11); }

section[data-testid="stSidebar"] :is([data-baseweb="input"], [data-baseweb="select"] > div, [data-testid="stTextInputRootElement"]) {
    border-radius: 14px !important; border-color: transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 20px;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { border-radius: 20px; }

.rag-promo {
    position: relative; overflow: hidden; margin-top: 1.6rem; padding: 1rem 1rem 1.1rem;
    border-radius: 22px; background: rgba(255, 255, 255, 0.07); border: 1px solid rgba(255, 255, 255, 0.08);
}
.rag-promo-title { color: #FFFFFF; font-weight: 600; font-size: 0.95rem; line-height: 1.3; margin-bottom: 0.4rem; }
.rag-promo-text { color: rgba(255, 255, 255, 0.55); font-size: 0.74rem; line-height: 1.55; max-width: 78%; }
.rag-promo-text b { color: #F2F2F3; font-weight: 600; }
.rag-promo-glow {
    position: absolute; right: -20px; bottom: -20px; width: 86px; height: 86px; border-radius: 50%;
    display: grid; place-items: center; padding: 0 14px 14px 0; color: rgba(255, 255, 255, 0.8);
    background: radial-gradient(circle at 35% 35%, #F28C6C, #C9472A);
    box-shadow: 0 0 42px rgba(232, 93, 58, 0.55);
}

/* ---------- Greeting, progress and status tiles ---------- */
.rag-greeting {
    font-size: clamp(2.4rem, 4.2vw, 3.5rem); font-weight: 500; line-height: 1.04;
    letter-spacing: -0.035em; color: var(--rag-ink); margin: 0.2rem 0 1.6rem;
}
.rag-progress { background: var(--rag-surface); border-radius: 28px; padding: 1.15rem 1.15rem 1.1rem 1.25rem; margin-bottom: 1rem; }
.rag-progress-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
.rag-progress-title { font-size: 1.06rem; font-weight: 500; color: var(--rag-ink); line-height: 1.3; }
.rag-progress-hint { font-size: 0.8rem; color: var(--rag-muted); margin-top: 0.25rem; }
.rag-bolt {
    width: 42px; height: 42px; border-radius: 50%; flex: none; display: grid; place-items: center;
    color: #FFFFFF; background: var(--rag-accent);
    box-shadow: 0 0 0 6px rgba(232, 93, 58, 0.14), 0 8px 18px rgba(232, 93, 58, 0.35);
}
.rag-progress-bar {
    display: flex; align-items: center; gap: 1rem; margin-top: 1rem;
    padding: 5px 16px 5px 5px; border-radius: 999px; background: rgba(0, 0, 0, 0.05);
}
.rag-progress-track { flex: 1; height: 24px; }
.rag-progress-fill { height: 100%; border-radius: 999px; background: #FFFFFF; box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08); }
.rag-progress-count { font-size: 0.8rem; font-weight: 700; color: var(--rag-ink); white-space: nowrap; }
.rag-progress-count span { color: var(--rag-muted); font-weight: 500; }

.rag-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.6rem; margin-bottom: 1.2rem; }
.rag-tile {
    min-width: 0; display: flex; flex-direction: column; align-items: center; gap: 0.45rem;
    background: var(--rag-surface); border-radius: 26px; padding: 0.8rem 0.35rem 0.75rem;
}
.rag-tile-icon {
    width: 40px; height: 40px; border-radius: 50%; display: grid; place-items: center;
    color: var(--rag-ink); background: #FFFFFF; box-shadow: 0 4px 10px rgba(0, 0, 0, 0.06);
}
.rag-tile-value {
    max-width: 100%; padding: 0 0.25rem; font-size: 0.76rem; font-weight: 600; color: var(--rag-ink);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.rag-tile-label { font-size: 0.66rem; color: var(--rag-muted); margin-top: -0.35rem; }

/* ---------- Knowledge base card ---------- */
.st-key-kb_card { background: var(--rag-surface); border-radius: 28px; padding: 1.2rem 1.25rem 1.3rem; }
.rag-card-title { font-size: 1.05rem; font-weight: 600; color: var(--rag-ink); line-height: 1.3; }
.rag-card-sub { font-size: 0.78rem; color: var(--rag-muted); }
.rag-kb-hint { font-size: 0.82rem; line-height: 1.5; color: var(--rag-muted); }

.st-key-kb_mode { margin-left: auto; }
.st-key-kb_mode [role="radiogroup"] {
    width: fit-content; padding: 4px; gap: 2px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.55); border: 1px solid rgba(255, 255, 255, 0.95);
}
.stMain button[data-variant="segmented_control"] {
    min-height: 0; padding: 0.35rem 0.95rem; border: none !important; border-radius: 999px !important;
    background: transparent !important; color: var(--rag-muted) !important; box-shadow: none !important;
}
.stMain button[data-variant="segmented_control"] p { color: inherit; font-size: 0.8rem; font-weight: 500; }
.stMain button[data-variant="segmented_control"][aria-checked="true"] {
    background: #FFFFFF !important; color: var(--rag-ink) !important; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
}

.stMain [data-testid="stWidgetLabel"] p { font-weight: 600; font-size: 0.84rem; color: var(--rag-ink); }
.stMain :is([data-baseweb="input"], [data-testid="stTextInputRootElement"]) {
    background: #FFFFFF !important; border-color: transparent !important; border-radius: 16px !important;
}
.stMain [data-testid="stTextInputRootElement"] > div { background: transparent !important; }
.stMain :is([data-baseweb="input"], [data-testid="stTextInputRootElement"]):focus-within {
    border-color: rgba(232, 93, 58, 0.7) !important; box-shadow: 0 0 0 3px rgba(232, 93, 58, 0.12);
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.7); border: 1.5px dashed #CFCFD4; border-radius: 22px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--rag-accent); background: #FFFFFF; }

.stButton > button { border-radius: 999px; font-weight: 600; }
.stMain [data-testid="stBaseButton-primary"] {
    background: var(--rag-accent); border: none; color: #FFFFFF; box-shadow: 0 8px 18px rgba(232, 93, 58, 0.3);
}
.stMain [data-testid="stBaseButton-primary"]:hover { background: var(--rag-accent-dark); color: #FFFFFF; }
.stMain [data-testid="stBaseButton-primary"] p { color: #FFFFFF; }
.stMain [data-testid="stBaseButton-secondary"] { background: #FFFFFF; border: none; color: var(--rag-ink); box-shadow: var(--rag-shadow); }
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius: 16px; border: none; }

/* ---------- Chat card ---------- */
.st-key-chat_card {
    position: relative; gap: 0.6rem; border-radius: 30px; padding: 1.1rem 1.25rem 1.25rem;
    background:
        radial-gradient(70% 42% at 50% -6%, rgba(232, 93, 58, 0.32) 0%, rgba(232, 93, 58, 0) 70%),
        linear-gradient(180deg, #E3E3E3 0%, #E9E9E9 100%);
}
.st-key-chat_clear { position: absolute; top: 0.9rem; right: 1rem; width: auto !important; z-index: 3; }
.st-key-chat_clear button p { color: var(--rag-muted); font-size: 0.8rem; }
.st-key-chat_clear button:hover p { color: var(--rag-ink); }
.rag-chat-head { display: flex; flex-direction: column; align-items: center; gap: 0.5rem; padding-top: 0.1rem; }
.rag-chat-badge {
    display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.42rem 0.95rem; border-radius: 999px;
    color: #FFFFFF; font-size: 0.8rem; font-weight: 600; background: var(--rag-accent);
    box-shadow: 0 0 0 5px rgba(232, 93, 58, 0.15), 0 8px 20px rgba(232, 93, 58, 0.35);
}
.rag-chat-status { display: flex; align-items: center; gap: 0.4rem; font-size: 0.74rem; color: var(--rag-muted); }
.rag-dot { width: 7px; height: 7px; border-radius: 50%; flex: none; background: #BDBDC2; }
.rag-dot.on { background: #22C55E; box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18); }

.st-key-chat_messages { gap: 0.55rem; padding-right: 0.3rem; }
[class*="st-key-msg_"] {
    flex: none; justify-content: center; width: fit-content !important;
    padding: 0.8rem 1.1rem; border-radius: 20px;
}
[class*="st-key-msg_user_"] { align-self: flex-end; margin-left: auto; max-width: 78%; background: rgba(0, 0, 0, 0.075); }
[class*="st-key-msg_assistant_"] { align-self: flex-start; max-width: 86%; background: #FFFFFF; box-shadow: 0 6px 16px rgba(0, 0, 0, 0.05); }
[class*="st-key-msg_"] p { font-size: 0.9rem; line-height: 1.55; color: var(--rag-ink); margin-bottom: 0.4rem; }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] > :first-child { margin-top: 0; }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] > :last-child,
[class*="st-key-msg_"] li:last-child > p { margin-bottom: 0; }
.rag-msg-time { text-align: right; font-size: 0.7rem; color: var(--rag-muted); margin-top: -0.25rem; }

.rag-sources { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
.rag-source-chip {
    display: flex; align-items: center; gap: 0.7rem; max-width: 220px; padding: 0.55rem 0.6rem 0.55rem 0.85rem;
    background: #FFFFFF; border-radius: 18px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
}
.rag-source-chip > div { min-width: 0; }
.rag-source-chip-name { font-size: 0.72rem; color: var(--rag-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rag-source-chip-page { font-size: 0.8rem; font-weight: 700; color: var(--rag-ink); }
.rag-ring { width: 30px; height: 30px; flex: none; }
.rag-ring circle { fill: none; stroke-width: 4; }
.rag-ring .track { stroke: #EDEDED; }
.rag-ring .fill { stroke: var(--rag-accent); stroke-linecap: round; }
.rag-source-more { font-size: 0.76rem; font-weight: 600; color: var(--rag-muted); padding: 0 0.4rem; }

.st-key-chat_messages [data-testid="stExpander"] details { background: rgba(255, 255, 255, 0.6); border: none; border-radius: 18px; }
.rag-source { background: #F6F6F6; border-radius: 14px; padding: 0.85rem 1rem; margin-bottom: 0.6rem; border-left: 3px solid var(--rag-accent); }
.rag-source:last-child { margin-bottom: 0; }
.rag-source-head { display: flex; align-items: center; flex-wrap: wrap; gap: 0.5rem; }
.rag-source-index { font-size: 0.68rem; font-weight: 700; color: #FFFFFF; background: var(--rag-ink); border-radius: 6px; padding: 0.1rem 0.42rem; }
.rag-source-name { font-size: 0.88rem; font-weight: 600; color: var(--rag-ink); word-break: break-all; }
.rag-source-page { font-size: 0.7rem; font-weight: 600; color: var(--rag-accent-dark); background: rgba(232, 93, 58, 0.12); border-radius: 999px; padding: 0.15rem 0.55rem; }
.rag-source-path { font-size: 0.72rem; color: var(--rag-muted); margin-top: 0.3rem; word-break: break-all; }
.rag-source-text { font-size: 0.84rem; line-height: 1.6; color: #3A3A3F; margin-top: 0.55rem; max-height: 240px; overflow-y: auto; }

.st-key-chat_card [data-testid="stChatInput"] {
    background: #FFFFFF !important; border: none !important; border-radius: 999px !important;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.06); padding-left: 0.6rem;
}
.st-key-chat_card [data-testid="stChatInput"] > div { background: transparent !important; border: none !important; }
.st-key-chat_card [data-testid="stChatInput"] textarea { color: var(--rag-ink); }
[data-testid="stChatInputSubmitButton"] { border-radius: 50% !important; }
[data-testid="stChatInputSubmitButton"]:not(:disabled) { background: var(--rag-accent) !important; color: #FFFFFF !important; }

/* ---------- Summary ---------- */
.rag-summary-head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin: 2rem 0 1rem; }
.rag-summary-title { font-size: 1.3rem; font-weight: 600; color: var(--rag-ink); letter-spacing: -0.01em; }
.rag-summary-pill {
    display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.45rem 1rem; border-radius: 999px;
    font-size: 0.8rem; font-weight: 600; color: var(--rag-ink);
    background: rgba(255, 255, 255, 0.6); border: 1px solid rgba(255, 255, 255, 0.95);
}
.rag-summary { display: grid; grid-template-columns: 1.5fr 1.35fr 0.85fr; gap: 1rem; }
.rag-stat { position: relative; overflow: hidden; min-height: 134px; padding: 1.1rem 1.2rem; border-radius: 28px; }
.rag-stat-label { font-size: 0.8rem; color: var(--rag-muted); }
.rag-stat-value { font-size: 1.45rem; font-weight: 600; color: var(--rag-ink); letter-spacing: -0.02em; margin-top: 0.1rem; }

.rag-stat.params { background: var(--rag-surface); }
.rag-arcs { position: absolute; left: -34px; bottom: -8px; width: 240px; }
.rag-arcs path { fill: none; stroke-width: 13; }
.rag-arcs .track { stroke: rgba(0, 0, 0, 0.07); }
.rag-arcs .outer { stroke: var(--rag-ink); stroke-linecap: round; }
.rag-arcs .inner { stroke: var(--rag-accent); stroke-linecap: round; }
.rag-params {
    position: absolute; top: 0.6rem; right: 0.6rem; bottom: 0.6rem; width: 54%;
    display: flex; flex-direction: column; justify-content: center; gap: 0.7rem;
    padding: 0.9rem 1.1rem; background: #FFFFFF; border-radius: 22px; box-shadow: 0 6px 16px rgba(0, 0, 0, 0.05);
}
.rag-param-label { display: flex; align-items: center; gap: 0.45rem; font-size: 0.76rem; color: var(--rag-ink); }
.rag-param-label i { width: 7px; height: 7px; border-radius: 50%; background: var(--rag-ink); }
.rag-param-label i.accent { background: var(--rag-accent); }
.rag-param-value { margin-left: 1rem; font-size: 1.05rem; font-weight: 700; color: var(--rag-ink); }
.rag-param-value span { color: var(--rag-muted); font-weight: 500; font-size: 0.85rem; }

.rag-stat.chunks { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; background: #FFFFFF; box-shadow: var(--rag-shadow); }
.rag-bars { display: flex; align-items: flex-end; gap: 6px; height: 96px; }
.rag-bar { position: relative; width: 7px; height: 100%; border-radius: 999px; background: rgba(0, 0, 0, 0.06); overflow: hidden; }
.rag-bar i { position: absolute; left: 0; right: 0; bottom: 0; border-radius: 999px; background: var(--rag-ink); }

.rag-stat.store { display: flex; flex-direction: column; justify-content: flex-end; background: linear-gradient(160deg, #5A5A5A 0%, #2E2E30 100%); }
.rag-stat.store .rag-stat-label { color: rgba(255, 255, 255, 0.6); }
.rag-stat.store .rag-stat-value { color: #FFFFFF; font-size: 1.25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rag-squiggle { position: absolute; top: 16px; left: 18px; width: 112px; }
.rag-squiggle polyline { fill: none; stroke: var(--rag-accent); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }

/* ---------- Responsive ---------- */
@media (max-width: 1100px) {
    .rag-summary { grid-template-columns: 1fr 1fr; }
    .rag-stat.store { grid-column: span 2; }
}
@media (max-width: 640px) {
    .stMain { margin: 0; height: 100%; border-radius: 0; }
    [data-testid="stMainBlockContainer"] { padding: 3.5rem 1rem 2rem; }
    .rag-tiles { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .rag-summary { grid-template-columns: 1fr; }
    .rag-stat.store { grid-column: auto; }
}
</style>
"""


def inject_custom_css():
    """Inject the theme: floating charcoal sidebar, frosted light canvas, coral accents."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_html(markup):
    """Render a single-line HTML snippet (no indentation, so markdown won't treat it as code)."""
    st.markdown(markup, unsafe_allow_html=True)


_MARKDOWN_ENTITIES = str.maketrans(
    {"\\": "&#92;", "*": "&#42;", "_": "&#95;", "`": "&#96;", "$": "&#36;", "~": "&#126;"}
)


def _html_text(value):
    """Escape a value for HTML; markdown-significant characters become entities so Streamlit shows them verbatim."""
    return html.escape(str(value)).translate(_MARKDOWN_ENTITIES)


def _now_label():
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def _has_api_key():
    return bool(st.session_state.get("google_api_key"))


def _vectorstore_name():
    if st.session_state.get("vector_store") is None:
        return ""
    return st.session_state.get("active_store_name") or "Loaded"


def _chunk_count():
    try:
        return st.session_state.vector_store._collection.count()
    except Exception:
        return None


_RETRIEVER_SHORT_NAMES = {RETRIEVER_TYPE: f"Top-{RETRIEVER_K}"}


def render_sidebar_brand():
    render_html(
        f'<div class="rag-brand"><div class="rag-nav-dot active">{ICON_SPARK}</div>'
        '<div><div class="rag-brand-name">RAG Chatbot</div>'
        '<div class="rag-brand-tag">Chat with your documents</div></div></div>'
    )


def sidebar_section_title(title, icon):
    render_html(
        f'<div class="rag-side-title"><div class="rag-nav-dot">{icon}</div>{html.escape(title)}</div>'
    )


def render_sidebar_note():
    render_html(
        '<div class="rag-promo"><div class="rag-promo-title">Settings apply on load</div>'
        f'<div class="rag-promo-text">Your <b>{_html_text(st.session_state.LLM_provider)}</b> API key, '
        f"<b>{_html_text(st.session_state.selected_model)}</b> parameters and "
        f"<b>{_html_text(st.session_state.retriever_type)}</b> are used when you create or open a vectorstore.</div>"
        f'<div class="rag-promo-glow">{ICON_BOLT}</div></div>'
    )


def render_greeting():
    if st.session_state.get("vector_store") is not None:
        title = "Ask anything<br>about your docs."
    else:
        title = "Let’s start<br>with your docs."
    render_html(f'<div class="rag-greeting" role="heading" aria-level="1">{title}</div>')


def render_progress_card():
    steps = (
        (_has_api_key(), f"Next: add your {st.session_state.get('LLM_provider', '')} API key in the sidebar."),
        (st.session_state.get("vector_store") is not None, "Next: create or open a vectorstore."),
        (
            any(m["role"] == "user" for m in st.session_state.get("messages", [])),
            "Next: ask your first question in the chat.",
        ),
    )
    done = sum(ok for ok, _ in steps)
    percent = round(100 * done / len(steps))
    hint = next((text for ok, text in steps if not ok), "All set. Your assistant is ready.")
    render_html(
        '<div class="rag-progress"><div class="rag-progress-top">'
        f'<div><div class="rag-progress-title">Your workspace is {percent}% ready</div>'
        f'<div class="rag-progress-hint">{_html_text(hint)}</div></div>'
        f'<div class="rag-bolt">{ICON_BOLT}</div></div>'
        '<div class="rag-progress-bar"><div class="rag-progress-track">'
        f'<div class="rag-progress-fill" style="width:{max(percent, 8)}%"></div></div>'
        f'<div class="rag-progress-count">{done}<span>/{len(steps)} steps</span></div></div></div>'
    )


def render_status_tiles():
    retriever = st.session_state.get("retriever_type") or "—"
    tiles = (
        (ICON_CPU, "Provider", st.session_state.get("LLM_provider") or "—", None),
        (ICON_LAYERS, "Model", st.session_state.get("selected_model") or "—", None),
        (ICON_SEARCH, "Retriever", _RETRIEVER_SHORT_NAMES.get(retriever, retriever), retriever),
        (ICON_GLOBE, "Language", (st.session_state.get("assistant_language") or "—").capitalize(), None),
        (ICON_DATABASE, "Store", _vectorstore_name() or "None", None),
    )
    markup = "".join(
        f'<div class="rag-tile" title="{_html_text(label)}: {_html_text(full or value)}">'
        f'<div class="rag-tile-icon">{icon}</div>'
        f'<div class="rag-tile-value">{_html_text(value)}</div>'
        f'<div class="rag-tile-label">{_html_text(label)}</div></div>'
        for icon, label, value, full in tiles
    )
    render_html(f'<div class="rag-tiles">{markup}</div>')


def render_chat_header():
    if "chain" in st.session_state:
        status = f'<i class="rag-dot on"></i>Grounded in {_html_text(_vectorstore_name() or "your vectorstore")}'
    else:
        status = '<i class="rag-dot"></i>Load a knowledge base to start'
    render_html(
        f'<div class="rag-chat-head"><div class="rag-chat-badge">{ICON_CHAT_SMALL} AI Chatbot</div>'
        f'<div class="rag-chat-status">{status}</div></div>'
    )


def source_chips(sources, limit=3):
    """Compact chips for the top-ranked sources; the ring shows the rank among the retrieved documents."""
    total = len(sources)
    chips = []
    for rank, source in enumerate(sources[:limit]):
        name = os.path.basename(source["source"]) or source["source"] or "Document"
        page = f"Page {source['page']}" if source["page"] else "Excerpt"
        fill = round(100 * (total - rank) / total)
        chips.append(
            f'<div class="rag-source-chip" title="{_html_text(source["source"])}">'
            f'<div><div class="rag-source-chip-name">{_html_text(name)}</div>'
            f'<div class="rag-source-chip-page">{_html_text(page)}</div></div>'
            '<svg class="rag-ring" viewBox="0 0 36 36"><circle class="track" cx="18" cy="18" r="14"/>'
            f'<circle class="fill" cx="18" cy="18" r="14" pathLength="100" stroke-dasharray="{fill} 100" '
            'transform="rotate(-90 18 18)"/></svg></div>'
        )
    if total > limit:
        chips.append(f'<span class="rag-source-more">+{total - limit} more</span>')
    return f'<div class="rag-sources">{"".join(chips)}</div>'


def source_document_card(index, source, page, content):
    """HTML card for one retrieved source document (name, page and text)."""
    name = os.path.basename(source) or source
    page_markup = (
        f'<span class="rag-source-page">Page {_html_text(page)}</span>' if page else ""
    )
    path_markup = (
        f'<div class="rag-source-path">{_html_text(source)}</div>'
        if name != source
        else ""
    )
    text = _html_text(content).replace("\r", "").replace("\n", "<br>")
    return (
        '<div class="rag-source"><div class="rag-source-head">'
        f'<span class="rag-source-index">{index}</span>'
        f'<span class="rag-source-name">{_html_text(name)}</span>{page_markup}</div>'
        f'{path_markup}<div class="rag-source-text">{text}</div></div>'
    )


def render_summary():
    temperature = float(st.session_state.get("temperature", 0.5))
    top_p = float(st.session_state.get("top_p", 0.95))
    chunks = _chunk_count()
    store = _vectorstore_name()

    sources_per_answer = [
        len(m["sources"]) for m in st.session_state.get("messages", []) if "sources" in m
    ][-13:]
    sources_per_answer = [0] * (13 - len(sources_per_answer)) + sources_per_answer
    peak = max(sources_per_answer) or 1
    bars = "".join(
        f'<div class="rag-bar"><i style="height:{round(100 * count / peak)}%"></i></div>'
        for count in sources_per_answer
    )

    if store:
        status = '<i class="rag-dot on"></i>Knowledge base ready'
    else:
        status = '<i class="rag-dot"></i>No knowledge base loaded'

    arcs = (
        '<svg class="rag-arcs" viewBox="0 0 240 130">'
        '<path class="track" d="M24 124A96 96 0 0 1 216 124"/>'
        f'<path class="outer" d="M24 124A96 96 0 0 1 216 124" pathLength="100" stroke-dasharray="{round(temperature * 100)} 100"/>'
        '<path class="track" d="M48 124A72 72 0 0 1 192 124"/>'
        f'<path class="inner" d="M48 124A72 72 0 0 1 192 124" pathLength="100" stroke-dasharray="{round(top_p * 100)} 100"/>'
        "</svg>"
    )
    render_html(
        '<div class="rag-summary-head"><div class="rag-summary-title">Summary</div>'
        f'<div class="rag-summary-pill">{status}</div></div>'
        '<div class="rag-summary">'
        f'<div class="rag-stat params">{arcs}<div class="rag-params">'
        '<div><div class="rag-param-label"><i></i>Temperature</div>'
        f'<div class="rag-param-value">{temperature:g}<span>/1.0</span></div></div>'
        '<div><div class="rag-param-label"><i class="accent"></i>Top-p</div>'
        f'<div class="rag-param-value">{top_p:g}<span>/1.0</span></div></div></div></div>'
        '<div class="rag-stat chunks" title="Bars: sources retrieved per answer">'
        '<div><div class="rag-stat-label">Chunks indexed</div>'
        f'<div class="rag-stat-value">{f"{chunks:,}" if chunks is not None else "—"}</div></div>'
        f'<div class="rag-bars">{bars}</div></div>'
        '<div class="rag-stat store">'
        '<svg class="rag-squiggle" viewBox="0 0 112 40"><polyline points="4,34 20,14 44,14 54,32 74,32 90,10 108,10 100,26"/></svg>'
        '<div class="rag-stat-label">Vectorstore</div>'
        f'<div class="rag-stat-value" title="{_html_text(store or "None")}">{_html_text(store or "None")}</div></div>'
        "</div>"
    )


####################################################################
#            Create app interface with streamlit
####################################################################
st.set_page_config(page_title="Chat With Your Data", page_icon="🤖", layout="wide")

st.session_state.LLM_provider = LLM_PROVIDER
st.session_state.retriever_type = RETRIEVER_TYPE
st.session_state.setdefault("error_message", "")


def sidebar_settings():
    """Sidebar: Google API key, model parameters and assistant language."""
    with st.sidebar:
        render_sidebar_brand()

        sidebar_section_title("Google Gemini", ICON_CPU)
        st.session_state.google_api_key = st.text_input(
            "Google API Key - [Get an API key](https://aistudio.google.com/app/apikey)",
            value=os.environ.get("GOOGLE_API_KEY", ""),
            type="password",
            placeholder="insert your API key",
        ).strip()

        sidebar_section_title("Model", ICON_LAYERS)
        with st.expander("**Models and parameters**"):
            st.session_state.selected_model = st.selectbox(
                "Choose Gemini model", GOOGLE_MODELS
            )
            st.session_state.temperature = st.slider(
                "temperature", min_value=0.0, max_value=1.0, value=0.5, step=0.1
            )
            st.session_state.top_p = st.slider(
                "top_p", min_value=0.0, max_value=1.0, value=0.95, step=0.05
            )

        sidebar_section_title("Assistant", ICON_GLOBE)
        with st.expander("**Assistant**", expanded=True):
            st.session_state.assistant_language = st.selectbox(
                "Assistant language", list(dict_welcome_message.keys())
            )

        sidebar_section_title("Retrieval", ICON_SEARCH)
        st.caption(
            f"{RETRIEVER_TYPE}: the {RETRIEVER_K} most similar chunks are sent to Gemini "
            f"(embeddings: {EMBEDDING_MODEL})."
        )

        render_sidebar_note()


def _missing_inputs_message(extra=()):
    """Build a 'Please ...' message from the missing inputs, or '' if nothing is missing."""
    missing = [] if _has_api_key() else ["insert your Google API key"]
    missing.extend(extra)
    if not missing:
        return ""
    if len(missing) == 1:
        return "Please " + missing[0] + "."
    return "Please " + ", ".join(missing[:-1]) + ", and " + missing[-1] + "."


def list_saved_vectorstores():
    return sorted(
        p.name
        for p in LOCAL_VECTOR_STORE_DIR.iterdir()
        if p.is_dir() and (p / "chroma.sqlite3").exists()
    )


def document_chooser():
    """Knowledge base card: create a new vectorstore from documents, or open a saved one."""
    title_col, mode_col = st.columns([1, 1], vertical_alignment="center")
    with title_col:
        render_html(
            '<div class="rag-card-title">Knowledge base</div>'
            '<div class="rag-card-sub">Chroma vectorstore</div>'
        )
    with mode_col:
        mode = st.segmented_control(
            "Knowledge base mode",
            ["Create new", "Open saved"],
            default="Create new",
            key="kb_mode",
            label_visibility="collapsed",
        )

    if mode != "Open saved":
        render_html(
            '<div class="rag-kb-hint">Upload PDF, TXT, DOCX or CSV files. They are loaded, '
            "embedded and ingested into a new vectorstore.</div>"
        )
        # 1. Select documents
        st.session_state.uploaded_file_list = st.file_uploader(
            label="**Select documents**",
            accept_multiple_files=True,
            type=(["pdf", "txt", "docx", "csv"]),
        )
        # 2. Name the vectorstore
        st.session_state.vector_store_name = st.text_input(
            label="**Vectorstore name**",
            placeholder="Vectorstore name",
            help="Documents will be loaded, embedded and ingested into a vectorstore (Chroma dB). "
            "Use letters, numbers, spaces, '-' or '_'.",
        ).strip()
        # 3. Process documents and create a Chroma vectorstore
        if st.button("Create Vectorstore", type="primary", width="stretch"):
            chain_RAG_blocks()
        if st.session_state.error_message:
            st.warning(st.session_state.error_message)

    else:
        render_html(
            '<div class="rag-kb-hint">Pick a vectorstore you created earlier. '
            "Your current API key and model settings are used to load it.</div>"
        )
        saved = list_saved_vectorstores()
        if not saved:
            st.info("No saved vectorstores yet. Create one first.")
            return

        selected = st.selectbox("**Saved vectorstores**", saved)
        if st.button("Open vectorstore", type="primary", width="stretch"):
            message = _missing_inputs_message()
            if message:
                st.warning(message)
            else:
                with st.spinner("Loading vectorstore..."):
                    try:
                        open_vectorstore(selected)
                        st.info(f"**{selected}** is loaded successfully.")
                    except Exception as e:
                        st.error(e)


####################################################################
#        Process documents and create vectorstore (Chroma dB)
####################################################################
def delte_temp_files():
    """delete files from the './data/tmp' folder"""
    files = glob.glob(TMP_DIR.as_posix() + "/*")
    for f in files:
        try:
            os.remove(f)
        except OSError:
            pass


def langchain_document_loader():
    """
    Create document loaders for PDF, TXT, CSV and DOCX files.
    https://python.langchain.com/docs/modules/data_connection/document_loaders/file_directory
    """

    documents = []

    txt_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True},
    )
    documents.extend(txt_loader.load())

    pdf_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.pdf", loader_cls=PyPDFLoader
    )
    documents.extend(pdf_loader.load())

    csv_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.csv",
        loader_cls=CSVLoader,
        loader_kwargs={"encoding": "utf8"},
    )
    documents.extend(csv_loader.load())

    doc_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.docx", loader_cls=Docx2txtLoader
    )
    documents.extend(doc_loader.load())
    return documents


def split_documents_to_chunks(documents):
    """Split documents to chunks using RecursiveCharacterTextSplitter."""

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1600, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return [chunk for chunk in chunks if chunk.page_content.strip()]


def select_embeddings_model():
    """Gemini embeddings used both to build and to query the vectorstore."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL, google_api_key=st.session_state.google_api_key
    )


def create_retriever(vector_store, k=RETRIEVER_K):
    """Vectorstore-backed similarity retriever returning the top k chunks."""
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def activate_vectorstore(vector_store, name):
    """Create the retriever, memory and chain for a vectorstore and reset the chat."""
    st.session_state.vector_store = vector_store
    st.session_state.active_store_name = name
    st.session_state.retriever = create_retriever(vector_store)
    st.session_state.chain, st.session_state.memory = create_ConversationalRetrievalChain(
        retriever=st.session_state.retriever,
        language=st.session_state.assistant_language,
    )
    clear_chat_history()


def open_vectorstore(name):
    persist_directory = LOCAL_VECTOR_STORE_DIR / name
    metadata_path = persist_directory / STORE_METADATA_FILE
    store_embedding_model = None
    if metadata_path.exists():
        store_embedding_model = json.loads(metadata_path.read_text()).get("embedding_model")
    if store_embedding_model != EMBEDDING_MODEL:
        raise ValueError(
            f"'{name}' was not built with Google {EMBEDDING_MODEL} embeddings, so it can't be "
            "searched with them. Create a new vectorstore from your documents instead."
        )

    vector_store = Chroma(
        embedding_function=select_embeddings_model(),
        persist_directory=persist_directory.as_posix(),
    )
    activate_vectorstore(vector_store, name)


def chain_RAG_blocks():
    """The RAG system is composed of:
    - 1. Retrieval: includes document loaders, text splitter, vectorstore and retriever.
    - 2. Memory.
    - 3. Conversational Retrieval chain.
    """
    name = st.session_state.vector_store_name
    extra = []
    if not st.session_state.uploaded_file_list:
        extra.append("select documents to upload")
    if not name:
        extra.append("provide a Vectorstore name")
    elif not re.fullmatch(r"[\w\- ]+", name):
        extra.append("use only letters, numbers, spaces, '-' or '_' in the Vectorstore name")
    elif (LOCAL_VECTOR_STORE_DIR / name).exists():
        extra.append(f"choose another Vectorstore name ('{name}' already exists)")

    st.session_state.error_message = _missing_inputs_message(extra)
    if st.session_state.error_message:
        return

    with st.spinner("Creating vectorstore..."):
        persist_directory = LOCAL_VECTOR_STORE_DIR / name
        try:
            # 1. Delete old temp files
            delte_temp_files()

            # 2. Upload selected documents to temp directory
            for uploaded_file in st.session_state.uploaded_file_list:
                with open(TMP_DIR / uploaded_file.name, "wb") as temp_file:
                    temp_file.write(uploaded_file.getvalue())

            # 3. Load documents with Langchain loaders
            documents = langchain_document_loader()

            # 4. Split documents to chunks
            chunks = split_documents_to_chunks(documents)
            if not chunks:
                st.session_state.error_message = (
                    "No text could be extracted from the selected documents."
                )
                return

            # 5. Embed the chunks and create the vectorstore
            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=select_embeddings_model(),
                persist_directory=persist_directory.as_posix(),
            )
            (persist_directory / STORE_METADATA_FILE).write_text(
                json.dumps({"embedding_model": EMBEDDING_MODEL})
            )

            # 6. Create retriever, memory and ConversationalRetrievalChain
            activate_vectorstore(vector_store, name)
            st.info(
                f"Vectorstore **{name}** is created successfully ({len(chunks)} chunks)."
            )

        except Exception as error:
            st.error(f"An error occurred: {error}")
        finally:
            delte_temp_files()


####################################################################
#          Create ConversationalRetrievalChain with memory
####################################################################


def create_memory():
    return ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer",
        input_key="question",
    )


def answer_template(language="english"):
    """Pass the standalone question along with the chat history and context
    to the `LLM` which will answer."""

    template = f"""Answer the question at the end, using only the following context (delimited by <context></context>).
If the answer is not in the context, say that you don't know.
Your answer must be in the language at the end.

<context>
{{chat_history}}

{{context}}
</context>

Question: {{question}}

Language: {language}.
"""
    return template


def create_ConversationalRetrievalChain(
    retriever,
    chain_type="stuff",
    language="english",
):
    """Create a ConversationalRetrievalChain.
    First, it passes the follow-up question along with the chat history to an LLM which rephrases
    the question and generates a standalone query.
    This query is then sent to the retriever, which fetches relevant documents (context)
    and passes them along with the standalone question and chat history to an LLM to answer.
    """

    # 1. Define the standalone_question prompt.
    condense_question_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template="""Given the following conversation and a follow up question,
rephrase the follow up question to be a standalone question, in its original language.\n\n
Chat History:\n{chat_history}\n
Follow Up Input: {question}\n
Standalone question:""",
    )

    # 2. Define the answer_prompt
    answer_prompt = ChatPromptTemplate.from_template(answer_template(language=language))

    # 3. Memory
    memory = create_memory()

    # 4. Instantiate LLMs: standalone_query_generation_llm & response_generation_llm
    standalone_query_generation_llm = ChatGoogleGenerativeAI(
        google_api_key=st.session_state.google_api_key,
        model=st.session_state.selected_model,
        temperature=0.1,
    )
    response_generation_llm = ChatGoogleGenerativeAI(
        google_api_key=st.session_state.google_api_key,
        model=st.session_state.selected_model,
        temperature=st.session_state.temperature,
        top_p=st.session_state.top_p,
    )

    # 5. Create the ConversationalRetrievalChain
    chain = ConversationalRetrievalChain.from_llm(
        condense_question_prompt=condense_question_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        condense_question_llm=standalone_query_generation_llm,
        llm=response_generation_llm,
        memory=memory,
        retriever=retriever,
        chain_type=chain_type,
        verbose=False,
        return_source_documents=True,
    )

    return chain, memory


def _welcome_message():
    return {
        "role": "assistant",
        "content": dict_welcome_message[st.session_state.assistant_language],
        "time": _now_label(),
    }


def clear_chat_history():
    """clear chat history and memory."""
    # 1. re-initialize messages
    st.session_state.messages = [_welcome_message()]
    # 2. Clear memory (history)
    try:
        st.session_state.memory.clear()
    except:
        pass


def _page_label(metadata):
    """1-based page label for PDF chunks ('' for other file types)."""
    if "page_label" in metadata:
        return str(metadata["page_label"])
    if "page" in metadata:
        return str(int(metadata["page"]) + 1)
    return ""


def get_response_from_LLM(prompt):
    """invoke the LLM and add the question, the answer and its source documents to the chat history.
    Returns True when an answer was added."""
    try:
        # 1. Invoke LLM
        response = st.session_state.chain.invoke({"question": prompt})
        answer = response["answer"]

        # 2. Keep the source documents with the answer so they survive reruns
        sources = [
            {
                "source": os.path.basename(str(document.metadata.get("source", ""))),
                "page": _page_label(document.metadata),
                "content": document.page_content,
            }
            for document in response["source_documents"]
        ]
        time_label = _now_label()
        st.session_state.messages.append({"role": "user", "content": prompt, "time": time_label})
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "time": time_label, "sources": sources}
        )
        return True

    except Exception as e:
        st.warning(e)
        return False


def render_message(index, message):
    """Chat bubble, plus timestamp (user) or source chips and documents (assistant)."""
    with st.container(key=f"msg_{message['role']}_{index}"):
        st.markdown(message["content"])

    if message["role"] == "user":
        if message.get("time"):
            render_html(f'<div class="rag-msg-time">{_html_text(message["time"])}</div>')
        return

    sources = message.get("sources") or []
    if sources:
        render_html(source_chips(sources))
        with st.expander(f"View {len(sources)} source documents"):
            st.markdown(
                "".join(
                    source_document_card(index, s["source"], s["page"], s["content"])
                    for index, s in enumerate(sources, start=1)
                ),
                unsafe_allow_html=True,
            )


def chat_panel():
    with st.container(key="chat_card"):
        with st.container(key="chat_clear"):
            st.button(
                "Clear",
                icon=":material/restart_alt:",
                type="tertiary",
                on_click=clear_chat_history,
                key="clear_chat",
                help="Clear chat history",
            )
        render_chat_header()
        messages_box = st.container(height=560, border=False, key="chat_messages")
        prompt = st.chat_input("Type something…", key="chat_prompt")

    with messages_box:
        messages = st.session_state.messages
        for index, message in enumerate(messages):
            render_message(index, message)

        if prompt:
            if not _has_api_key():
                st.info(
                    f"Please insert your {st.session_state.LLM_provider} API key to continue."
                )
            elif "chain" not in st.session_state:
                st.info("Please create or open a vectorstore first.")
            else:
                render_message(
                    len(messages), {"role": "user", "content": prompt, "time": _now_label()}
                )
                with st.spinner("Searching your documents..."):
                    answered = get_response_from_LLM(prompt=prompt)
                if answered:
                    render_message(len(messages) - 1, messages[-1])


####################################################################
#                         Chatbot
####################################################################
def chatbot():
    inject_custom_css()
    sidebar_settings()

    if "messages" not in st.session_state:
        st.session_state.messages = [_welcome_message()]

    left, right = st.columns([1, 1.1], gap="large")
    with left:
        overview = st.container()
        with st.container(key="kb_card"):
            document_chooser()
    with right:
        chat_panel()

    # Filled last so they reflect vectorstore and chat changes made during this run.
    with overview:
        render_greeting()
        render_progress_card()
        render_status_tiles()
    render_summary()


if __name__ == "__main__":
    chatbot()
