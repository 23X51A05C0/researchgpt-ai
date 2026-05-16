"""
ResearchGPT AI - Frontend (app.py)
Full-featured Streamlit UI: Abstract, Summary, Key Points,
Methodology, Literature Review, Research Outline, Citations, Q&A RAG.

FIX: Added sequential processing and small delays to prevent API rate limiting.
"""

import streamlit as st
import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from backend.main import (
    extract_text_from_pdf,
    summarize_text,
    extract_key_points,
    load_data_txt,
    extract_abstract,
    extract_citations,
)

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchGPT AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Premium CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #0a192f 100%);
    color: #e2e8f0;
}

.hero-header { text-align: center; padding: 2rem 1rem 0.5rem 1rem; }
.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #a78bfa 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0; line-height: 1.2;
}
.hero-subtitle { font-size: 1rem; color: #94a3b8; margin-top: 0.4rem; }

.feature-row {
    display: flex; justify-content: center;
    gap: 0.5rem; flex-wrap: wrap; margin: 0.8rem 0 1.5rem 0;
}
.badge {
    background: rgba(56,189,248,0.1);
    border: 1px solid rgba(56,189,248,0.3);
    color: #38bdf8; padding: 0.25rem 0.8rem;
    border-radius: 999px; font-size: 0.75rem; font-weight: 500;
}

.result-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px; padding: 1.5rem; margin: 0.8rem 0;
    backdrop-filter: blur(10px);
}
.card-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.15rem; font-weight: 700;
    color: #38bdf8; margin-bottom: 0.75rem;
}

section[data-testid="stSidebar"] {
    background: rgba(10,14,26,0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important; width: 100% !important;
    transition: all 0.3s ease !important;
}

.status-box {
    background: linear-gradient(135deg, rgba(56,189,248,0.08), rgba(129,140,248,0.08));
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 12px; padding: 1rem 1.2rem; margin: 0.8rem 0;
    font-size: 0.9rem; color: #cbd5e1;
}

.stTabs [data-baseweb="tab"] { color: #94a3b8 !important; }
.stTabs [aria-selected="true"] { color: #38bdf8 !important; border-bottom-color: #38bdf8 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Helper: check API key ─────────────────────────────────────────────────────
def check_api_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "")
    return bool(key and key not in ("your_gemini_api_key_here", ""))

# ─── Session state init ───────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "pdf_context": "",
    "raw_text": "",
    "pdf_processed": False,
    "abstract": "",
    "summary": "",
    "key_points": "",
    "citations": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── Hero Header ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1 class="hero-title">🔬 ResearchGPT AI</h1>
    <p class="hero-subtitle">Advanced Academic Research Assistant</p>
    <div class="feature-row">
        <span class="badge">📄 PDF Analysis</span>
        <span class="badge">📋 Abstract</span>
        <span class="badge">📝 Summary</span>
        <span class="badge">💡 Key Points</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 Document Hub")
    if check_api_key():
        st.success("✅ API Key Loaded")
    else:
        st.error("❌ API Key Missing")

    st.divider()
    
    with st.expander("📚 Built-in Dataset"):
        if st.button("Load data.txt"):
            st.session_state.raw_text = load_data_txt()
            if st.session_state.raw_text:
                st.session_state.pdf_processed = True
                st.success("Dataset loaded!")

    st.divider()
    pdf_docs = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])

    if st.button("🚀 Analyze & Generate All Insights"):
        if not check_api_key():
            st.error("Set API key in .env")
        elif not pdf_docs and not st.session_state.pdf_processed:
            st.warning("Upload a PDF first")
        else:
            if pdf_docs:
                with st.spinner("Extracting text..."):
                    st.session_state.raw_text = extract_text_from_pdf(pdf_docs)
                    st.session_state.pdf_processed = True

            # Process features sequentially with small delays to respect rate limits
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            steps = [
                ("📋 Abstract", extract_abstract, "abstract"),
                ("📝 Summary", summarize_text, "summary"),
                ("💡 Key Points", extract_key_points, "key_points"),
                ("📌 Citations", extract_citations, "citations"),
            ]

            for i, (name, func, key) in enumerate(steps):
                status_text.text(f"Generating {name}...")
                st.session_state[key] = func(st.session_state.raw_text)
                progress_bar.progress((i + 1) / len(steps))
                time.sleep(1.5) # Extra safety delay

            status_text.text("✅ All insights generated!")
            st.balloons()

    if st.button("🔄 Reset"):
        for k, v in defaults.items(): st.session_state[k] = v
        st.rerun()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tabs = st.tabs(["📋 Abstract", "📝 Summary", "💡 Key Points", "📌 Citations"])

def render_tab(tab_idx, title, content, download_name):
    with tabs[tab_idx]:
        st.markdown(f"### {title}")
        if content:
            st.markdown(f'<div class="result-card"><div class="card-title">{title}</div>{content}</div>', unsafe_allow_html=True)
            st.download_button(f"⬇️ Download {title}", content, download_name)
        elif st.session_state.pdf_processed:
            st.info(f"Click 'Analyze All' in sidebar to generate {title.lower()}.")
        else:
            st.info("Upload a document first.")

render_tab(0, "Abstract", st.session_state.abstract, "abstract.txt")
render_tab(1, "Summary", st.session_state.summary, "summary.txt")
render_tab(2, "Key Points", st.session_state.key_points, "key_points.txt")
render_tab(3, "Citations", st.session_state.citations, "citations.txt")


