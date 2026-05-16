"""
ResearchGPT AI - Backend (main.py)
Handles PDF extraction, abstract extraction, summarization, 
key point extraction, and citation extraction via LangChain + Gemini.

FIX: Added robust retry logic to handle 429 Resource Exhausted errors.
"""

import os
import re
import time
import random
from PyPDF2 import PdfReader
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# ─── Load environment variables ────────────────────────────────────────────────
load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# ─── Model name ────────────────────────────────────────────────────────────────
MODEL_NAME = "gemini-2.5-flash-lite"

def _get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini LLM instance with proper model string."""
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME, 
        temperature=temperature,
        convert_system_message_to_human=True
    )

def _invoke_with_retry(llm: ChatGoogleGenerativeAI, prompt: str, max_retries: int = 5):
    """Invoke the LLM with exponential backoff to handle 429 errors."""
    for i in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str:
                wait_time = (2 ** i) + random.random() * 2 + 2
                print(f"⚠️ Rate limited (429). Retrying in {wait_time:.2f}s... (Attempt {i+1}/{max_retries})")
                time.sleep(wait_time)
                continue
            raise e
    raise Exception(f"❌ Failed after {max_retries} retries due to rate limiting.")

# ─── PDF Extraction ─────────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_docs) -> str:
    """Extract raw text from a list of uploaded PDF file objects."""
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ─── Load data.txt ───────────────────────────────────────────────────────────────
def load_data_txt() -> str:
    """Load the built-in research paper dataset from data.txt."""
    data_path = os.path.join(os.path.dirname(__file__), "data.txt")
    if os.path.exists(data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""

# ─── Abstract Extraction ──────────────────────────────────────────────────────────
def extract_abstract(text: str) -> str:
    """Extract abstract with retry logic."""
    if not text: return "No text provided."
    llm = _get_llm(temperature=0.1)
    prompt = f"""Extract the ABSTRACT from this research document.
If no explicit abstract exists, write a 200-word abstract based on the content.
Document (start): {text[:15000]}
Abstract:"""
    try:
        response = _invoke_with_retry(llm, prompt)
        return response.content.strip()
    except Exception as e:
        return f"❌ Error extracting abstract: {str(e)}"

# ─── Summarization ───────────────────────────────────────────────────────────────
def summarize_text(text: str) -> str:
    """Generate structured summary with retry logic."""
    if not text: return "No text provided."
    llm = _get_llm(temperature=0.3)
    prompt = f"""Produce a structured summary:
## 🎯 Research Objective
## 🔬 Methodology
## 📊 Key Results
## ✅ Conclusions
Document: {text[:30000]}
Summary:"""
    try:
        response = _invoke_with_retry(llm, prompt)
        return response.content.strip()
    except Exception as e:
        return f"❌ Error during summarization: {str(e)}"

# ─── Key Point Extraction ─────────────────────────────────────────────────────────
def extract_key_points(text: str) -> str:
    """Extract key points with retry logic."""
    if not text: return "No text provided."
    llm = _get_llm(temperature=0.2)
    prompt = f"""Extract main key points from this document. 
Format as bullet points under headings: Core Contributions, Results, Limitations.
Document: {text[:30000]}
Key Points:"""
    try:
        response = _invoke_with_retry(llm, prompt)
        return response.content.strip()
    except Exception as e:
        return f"❌ Error during key point extraction: {str(e)}"

# ─── Citation Extractor ──────────────────────────────────────────────────────────
def extract_citations(text: str) -> str:
    """Extract citations with retry logic."""
    if not text: return "No text provided."
    llm = _get_llm(temperature=0.1)
    prompt = f"""Extract and list all references mentioned in this document.
Document: {text[:30000]}
Citations:"""
    try:
        response = _invoke_with_retry(llm, prompt)
        return response.content.strip()
    except Exception as e:
        return f"❌ Error extracting citations: {str(e)}"
