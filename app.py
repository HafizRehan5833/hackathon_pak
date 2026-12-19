import base64
import hashlib
import html
import io
import json
import os
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pypdf import PdfReader

# Load .env from the app folder first, then from the current directory.
# Existing environment variables are never overridden.
load_dotenv(Path(__file__).with_name(".env"))
load_dotenv()

st.set_page_config(
    page_title="AI Visual Concept Deconstructor",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Inject modern, cohesive CSS styling for the Streamlit frontend."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Main container spacing */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #1e1b4b 0%, #312e81 48%, #4338ca 100%);
            border-radius: 16px;
            padding: 2rem 2.25rem;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(49, 46, 129, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            color: #e0e7ff;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.5rem 0;
            color: #ffffff;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            line-height: 1.55;
            color: #c7d2fe;
            margin: 0;
            max-width: 780px;
        }

        /* Result Header & Meta Pills */
        .result-header-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin: 1rem 0 1.25rem 0;
        }
        .result-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.6rem 0;
        }
        .meta-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .meta-pill {
            display: inline-flex;
            align-items: center;
            background: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }

        /* Explanation Cards */
        .callout-card {
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            border-left: 4px solid;
        }
        .callout-oneliner {
            background: #eff6ff;
            border-color: #3b82f6;
            color: #1e3a8a;
        }
        .callout-analogy {
            background: #ecfdf5;
            border-color: #10b981;
            color: #064e3b;
        }
        .callout-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
            opacity: 0.85;
        }
        .callout-text {
            font-size: 1rem;
            line-height: 1.55;
            margin: 0;
        }

        /* Key Term Cards */
        .term-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .term-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #312e81;
            margin-bottom: 0.3rem;
        }
        .term-meaning {
            font-size: 0.88rem;
            color: #334155;
            line-height: 1.5;
            margin: 0;
        }

        /* Stepper Cards */
        .step-card {
            display: flex;
            gap: 1rem;
            align-items: flex-start;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .step-badge {
            flex-shrink: 0;
            width: 32px;
            height: 32px;
            border-radius: 999px;
            background: #4f46e5;
            color: #ffffff;
            font-weight: 700;
            font-size: 0.9rem;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .step-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.25rem 0;
        }
        .step-body {
            font-size: 0.92rem;
            color: #334155;
            line-height: 1.55;
            margin: 0;
        }

        /* Example Cards */
        .example-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .example-title {
            font-size: 1rem;
            font-weight: 700;
            color: #1e293b;
            margin: 0 0 0.5rem 0;
        }
        .example-scenario {
            font-size: 0.9rem;
            color: #334155;
            line-height: 1.55;
            margin: 0 0 0.65rem 0;
        }
        .example-connection {
            font-size: 0.84rem;
            color: #4338ca;
            background: #eef2ff;
            padding: 0.5rem 0.75rem;
            border-radius: 8px;
            line-height: 1.45;
            margin: 0;
        }

        /* Tabs polish */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #f1f5f9;
            padding: 5px;
            border-radius: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 0.95rem;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .stTabs [aria-selected="true"] {
            background-color: #ffffff !important;
            color: #312e81 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Gemini models. Flash-Lite uses the fewest credits; Flash is more accurate.
# Verify these IDs in Google AI Studio if you see a "model not found" error.
MODELS = {
    "Gemini 3.1 Flash-Lite (cheapest, default)": "gemini-3.1-flash-lite",
    "Gemini 3.5 Flash (most accurate)": "gemini-3.5-flash",
}
EMBED_MODEL = "gemini-embedding-001"

LANGUAGES = {
    "English": "Write all explanations, labels, examples, and quiz items in clear, simple English.",
    "Roman Urdu": (
        "Write all explanations, analogies, step-by-step points, examples, and quiz items in "
        "natural, easy-to-read Roman Urdu (Urdu written in English/Latin alphabet, as commonly used "
        "in Pakistan). Keep standard technical terms, formulas, and JSON keys in English."
    ),
    "Bilingual (English + Roman Urdu)": (
        "For every explanation, step, example, and quiz question, write a short English line "
        "followed by its easy Roman Urdu meaning in parentheses or on the next line. "
        "Keep all JSON keys in English."
    ),
}

LEVELS = ["Beginner (ELI5)", "High School / Intermediate", "University / Technical"]

DECON_QUERIES = [
    "the main concept or topic this document explains",
    "key definitions and terminology",
    "step-by-step process, mechanism, or how it works",
    "real-world examples, applications, or case studies",
    "important facts, formulas, and conclusions",
]

STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "was", "with",
    "this", "that", "from", "have", "has", "had", "its", "they", "their", "what", "which",
    "who", "how", "why", "when", "where", "into", "about", "also", "than", "then", "there",
}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def build_core_system_prompt(language: str, level: str, grounded: bool = False) -> str:
    lang_instruction = LANGUAGES[language]
    if grounded:
        grounding = (
            "\nGrounding rules (the input is document excerpts labeled [S1], [S2] ... with page numbers):\n"
            "- Use ONLY information found in the excerpts. If something is not covered, write "
            "\"not covered in the document\" instead of guessing.\n"
            "- Add the matching source tag, such as [S3], after each factual sentence in explanations, "
            "steps, examples, and quiz explanations.\n"
            "- List every source tag you used in \"sources_used\", for example [\"S1\", \"S4\"].\n"
            "- Ignore headers, footers, references, and page numbers."
        )
    else:
        grounding = "\n- Set \"sources_used\" to []."
    return f"""You are an expert educator, visual thinker, and instructional designer.
Your task is to deconstruct the given concept (from text, an image, or document excerpts) for a student at the **{level}** level.

Language requirement: {lang_instruction}

Respond ONLY with a valid JSON object matching this exact schema (keep JSON keys in English):
{{
  "title": "Short clear title of the concept",
  "sources_used": [],
  "simplified_explanation": {{
    "one_liner": "One-sentence plain summary",
    "detailed_explanation": "Clear 2-3 sentence easy explanation",
    "analogy": "Everyday analogy that makes the concept click",
    "key_terms": [
      {{"term": "Key term", "meaning": "Simple 1-sentence definition"}}
    ]
  }},
  "concept_map": {{
    "description": "1-2 sentence overview of how the ideas connect",
    "nodes": [
      {{"id": "N1", "label": "Main Concept", "detail": "1 short sentence explaining this node"}},
      {{"id": "N2", "label": "Sub Concept", "detail": "1 short sentence explaining this node"}}
    ],
    "edges": [
      {{"from": "N1", "to": "N2", "label": "short relation"}}
    ]
  }},
  "step_by_step": [
    {{
      "step_number": 1,
      "title": "Short step title",
      "explanation": "What happens in this step and why it matters"
    }}
  ],
  "real_world_examples": [
    {{
      "title": "Example title",
      "scenario": "Concrete real-life situation",
      "connection": "How it demonstrates the concept"
    }}
  ],
  "quiz": [
    {{
      "question": "Clear multiple-choice question",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer_index": 0,
      "explanation": "Short explanation of why this option is correct"
    }}
  ]
}}

Rules:
- Include 3 to 5 items in key_terms.
- Include 5 to 8 nodes in concept_map.nodes (first node N1 must be the main root concept). Keep every node label under 24 characters and detail concise.
- Include connected directed edges in concept_map.edges using only node IDs defined in concept_map.nodes. Keep edge labels under 18 characters.
- Include 4 to 6 items in step_by_step.
- Include 3 concrete items in real_world_examples.
- Include 4 multiple-choice questions in quiz, each with exactly 4 options and an integer `answer_index` from 0 to 3.
- Stay accurate, concise, and strictly grounded in the provided input.{grounding}"""


def build_simulation_system_prompt(language: str, level: str) -> str:
    lang_instruction = LANGUAGES[language]
    return f"""You are a creative front-end educator who builds compact, self-contained interactive HTML/CSS/JS learning simulations.

Create a clean, working, responsive interactive simulation that lets a **{level}** learner experiment with the given concept (using sliders, buttons, toggles, or clickable steps that visually update a diagram, chart, progress indicator, or animated SVG/Canvas in real time).

Language requirement for all visible UI labels and short instructions: {lang_instruction}

Output ONLY raw HTML starting with `<!DOCTYPE html>` and ending with `</html>`.
Do NOT wrap in markdown code fences. Do NOT include any external CDN links, external images, or external scripts. Use clean light/neutral styling with clear contrast, large readable fonts, a max width of 100%, and zero console errors."""


def build_tutor_system_prompt(data: Dict[str, Any], language: str, level: str, grounded: bool) -> str:
    lang_instruction = LANGUAGES[language]
    title = data.get("title", "this concept")
    simp = data.get("simplified_explanation", {})
    summary = simp.get("detailed_explanation", "")
    steps = "; ".join(
        f"Step {s.get('step_number', i+1)}: {s.get('title', '')}"
        for i, s in enumerate(data.get("step_by_step", []))
    )
    terms = ", ".join(t.get("term", "") for t in simp.get("key_terms", []))
    prompt = (
        f"You are a friendly, patient AI tutor helping a **{level}** student understand "
        f"'{title}'.\n"
        f"Context summary: {summary}\n"
        f"Steps covered: {steps}\n"
        f"Key terms: {terms}\n\n"
        f"Language requirement: {lang_instruction}\n"
        "Give clear, concise, encouraging answers (under 180 words unless the student asks for depth). "
        "Use short examples or analogies when helpful, and end occasionally with a quick check-in question "
        "to keep the student actively engaged."
    )
    if grounded:
        prompt += (
            "\n\nThe student uploaded a document. Answer from the EXCERPTS provided in the latest message. "
            "Cite the source tag and page after each claim, like [S4, p. 3]. If the excerpts do not "
            "contain the answer, say so instead of guessing."
        )
    return prompt


# ---------------------------------------------------------------------------
# Config and Gemini client
# ---------------------------------------------------------------------------

def get_api_key() -> Tuple[str, str]:
    """Return (key, source). Checks .env / environment first, then Streamlit secrets."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key, ".env"
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip(), "Streamlit secrets"
    except Exception:
        pass
    return "", ""


@st.cache_resource
def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def strip_html_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def llm_json(api_key: str, model: str, system: str, contents: Any,
             temperature: float = 0.2, max_tokens: int = 4000) -> Dict[str, Any]:
    response = get_client(api_key).models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        ),
    )
    return extract_json_object(response.text or "{}")


def llm_text(api_key: str, model: str, system: str, contents: Any,
             temperature: float, max_tokens: int) -> str:
    response = get_client(api_key).models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    return (response.text or "").strip()


def embed_texts(api_key: str, texts: List[str], task_type: str) -> np.ndarray:
    client = get_client(api_key)
    vectors: List[List[float]] = []
    for i in range(0, len(texts), 64):
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i : i + 64],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in resp.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10)


# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------

def encode_image_to_jpeg_bytes(uploaded_file, max_size: int = 1280, quality: int = 85) -> bytes:
    image = Image.open(uploaded_file)
    if image.mode in ("RGBA", "P"):
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "RGBA":
            background.paste(image, mask=image.split()[3])
        else:
            background.paste(image)
        image = background
    else:
        image = image.convert("RGB")
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# PDF extraction, chunking, and retrieval (RAG)
# ---------------------------------------------------------------------------

def _clean_page_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)
    return text.strip()


def _strip_repeated_lines(pages: List[str]) -> List[str]:
    """Remove headers, footers, and bare page numbers that repeat across pages."""
    if len(pages) < 3:
        return pages
    counts: Counter = Counter()
    for p in pages:
        for line in {l.strip() for l in p.splitlines() if l.strip()}:
            counts[line] += 1
    threshold = max(2, len(pages) // 2)
    noisy = {l for l, c in counts.items() if c >= threshold and len(l) < 80}
    cleaned = []
    for p in pages:
        kept = [
            l for l in p.splitlines()
            if l.strip() not in noisy and not re.fullmatch(r"\d{1,4}", l.strip())
        ]
        cleaned.append("\n".join(kept))
    return cleaned


def extract_pages(file_bytes: bytes) -> Tuple[List[Tuple[int, str]], int]:
    """Return [(page_number, clean_text)] for non-empty pages, plus total page count."""
    reader = PdfReader(io.BytesIO(file_bytes))
    raw = [p.extract_text() or "" for p in reader.pages]
    stripped = _strip_repeated_lines(raw)
    pages: List[Tuple[int, str]] = []
    for number, text in enumerate(stripped, start=1):
        cleaned = _clean_page_text(text)
        if cleaned:
            pages.append((number, cleaned))
    return pages, len(reader.pages)


def build_chunks(pages: List[Tuple[int, str]], size: int = 1000, overlap: int = 150) -> List[Dict[str, Any]]:
    """Split each page into overlapping chunks that keep their page number."""
    chunks: List[Dict[str, Any]] = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            if end < len(text):
                cut = text.rfind(". ", start + size // 2, end)
                if cut != -1:
                    end = cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"id": len(chunks) + 1, "page": page_no, "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def build_pdf_index(api_key: str, file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Build (or reuse from session) a searchable index for the uploaded PDF."""
    digest = hashlib.sha256(file_bytes).hexdigest()
    cached = st.session_state.get("pdf_index")
    if cached and cached["digest"] == digest:
        return cached

    pages, total_pages = extract_pages(file_bytes)
    chunks = build_chunks(pages)
    embeddings = None
    embed_error = None
    if chunks and api_key:
        try:
            embeddings = embed_texts(api_key, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
        except Exception as exc:
            embed_error = str(exc)

    index = {
        "digest": digest,
        "name": file_name,
        "total_pages": total_pages,
        "text_pages": len(pages),
        "chunks": chunks,
        "embeddings": embeddings,
        "embed_error": embed_error,
    }
    st.session_state["pdf_index"] = index
    return index


def keyword_scores(chunks: List[Dict[str, Any]], query: str) -> np.ndarray:
    terms = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in STOPWORDS]
    scores = np.zeros(len(chunks), dtype=np.float32)
    for i, c in enumerate(chunks):
        words = Counter(re.findall(r"[a-z0-9]+", c["text"].lower()))
        scores[i] = sum(words[t] for t in terms) / (1 + len(words) ** 0.5)
    return scores


def search_index(index: Dict[str, Any], api_key: str, query: str, k: int) -> List[Dict[str, Any]]:
    chunks = index["chunks"]
    if not chunks:
        return []
    scores = None
    if index.get("embeddings") is not None and api_key:
        try:
            q_vec = embed_texts(api_key, [query], "RETRIEVAL_QUERY")[0]
            scores = index["embeddings"] @ q_vec
        except Exception:
            scores = None
    if scores is None:
        scores = keyword_scores(chunks, query)
    top = np.argsort(-scores)[:k]
    return [chunks[i] for i in top]


def gather_excerpts(index: Dict[str, Any], api_key: str, focus: str,
                    per_query: int = 5, cap: int = 14) -> List[Dict[str, Any]]:
    queries = list(DECON_QUERIES)
    if focus.strip():
        queries.insert(0, focus.strip())
    seen: Dict[int, Dict[str, Any]] = {}
    for q in queries:
        for c in search_index(index, api_key, q, per_query):
            seen.setdefault(c["id"], c)
    picked = list(seen.values())[:cap]
    return sorted(picked, key=lambda c: c["id"])


def format_context(chunks: List[Dict[str, Any]]) -> str:
    return "\n\n".join(f"[S{c['id']} | page {c['page']}]\n{c['text']}" for c in chunks)


# ---------------------------------------------------------------------------
# LLM task wrappers
# ---------------------------------------------------------------------------

def run_deconstruction(api_key: str, model: str, language: str, level: str,
                       text_input: str = "", image_bytes: Optional[bytes] = None,
                       pdf_excerpts: Optional[List[Dict[str, Any]]] = None,
                       doc_name: str = "", total_pages: int = 0, focus: str = "") -> Dict[str, Any]:
    if image_bytes:
        contents: Any = [
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            "Deconstruct the visual concept, diagram, notes, or subject shown in this image."
            + (f"\nAdditional user note: {text_input.strip()}" if text_input.strip() else ""),
        ]
        system = build_core_system_prompt(language, level, grounded=False)
    elif pdf_excerpts is not None:
        contents = (
            f"Document: {doc_name} ({total_pages} pages)\n"
            f"Focus requested by the user: {focus.strip() or 'none'}\n\n"
            f"Excerpts from the document:\n{format_context(pdf_excerpts)}\n\n"
            "Deconstruct the main concept this document teaches."
        )
        system = build_core_system_prompt(language, level, grounded=True)
    else:
        contents = f"Deconstruct this concept / content:\n\n{text_input.strip()}"
        system = build_core_system_prompt(language, level, grounded=False)

    return llm_json(api_key, model, system, contents, temperature=0.2, max_tokens=4000)


def call_llm_simulation(api_key: str, model: str, concept_title: str, concept_summary: str,
                        steps: List[Dict[str, Any]], language: str, level: str) -> str:
    steps_text = "\n".join(
        f"{s.get('step_number', i+1)}. {s.get('title', '')}: {s.get('explanation', '')}"
        for i, s in enumerate(steps)
    )
    user_prompt = (
        f"Concept Title: {concept_title}\n"
        f"Summary: {concept_summary}\n"
        f"Key Steps:\n{steps_text}\n\n"
        "Build one clean, interactive HTML/CSS/JS simulation to help the student play with and understand this concept."
    )
    raw = llm_text(api_key, model, build_simulation_system_prompt(language, level),
                   user_prompt, temperature=0.4, max_tokens=6000)
    return strip_html_fences(raw)


def call_llm_tutor(api_key: str, model: str, data: Dict[str, Any],
                   chat_history: List[Dict[str, str]], language: str, level: str,
                   excerpts: Optional[List[Dict[str, Any]]] = None) -> str:
    recent = chat_history[-6:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]

    contents: List[types.Content] = []
    for m in recent[:-1]:
        role = "model" if m["role"] == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))

    last_question = recent[-1]["content"]
    if excerpts:
        last_question = (
            f"Document excerpts:\n{format_context(excerpts)}\n\nStudent question: {last_question}"
        )
    contents.append(types.Content(role="user", parts=[types.Part(text=last_question)]))

    return llm_text(
        api_key, model,
        build_tutor_system_prompt(data, language, level, grounded=bool(excerpts)),
        contents, temperature=0.5, max_tokens=800,
    )


# ---------------------------------------------------------------------------
# Visual rendering (concept map, exports)
# ---------------------------------------------------------------------------

def build_mermaid_from_graph(cmap: Dict[str, Any]) -> str:
    if cmap.get("mermaid"):
        return str(cmap["mermaid"]).strip()
    nodes = cmap.get("nodes", [])
    edges = cmap.get("edges", [])
    if not nodes:
        return ""
    lines = ["flowchart TD"]
    for n in nodes:
        nid = re.sub(r"[^A-Za-z0-9_]", "", str(n.get("id", "N"))) or "N"
        lbl = str(n.get("label", "")).replace('"', "'")
        lines.append(f'    {nid}["{lbl}"]')
    for e in edges:
        src = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("from", "")))
        dst = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("to", "")))
        lbl = str(e.get("label", "")).replace('"', "'").strip()
        if src and dst:
            if lbl:
                lines.append(f'    {src} -->|"{lbl}"| {dst}')
            else:
                lines.append(f"    {src} --> {dst}")
    return "\n".join(lines)


def render_instant_concept_map(cmap: Dict[str, Any], height: int = 430) -> None:
    raw_nodes = cmap.get("nodes", [])
    raw_edges = cmap.get("edges", [])

    if not raw_nodes and cmap.get("mermaid"):
        st.code(cmap["mermaid"], language="mermaid")
        return

    nodes_by_id: Dict[str, Dict[str, str]] = {}
    order: List[str] = []
    for i, n in enumerate(raw_nodes):
        nid = str(n.get("id") or f"N{i+1}")
        label = str(n.get("label") or nid)
        detail = str(n.get("detail") or "")
        nodes_by_id[nid] = {"id": nid, "label": label, "detail": detail}
        order.append(nid)

    if not order:
        st.warning("No concept map nodes were returned. Try regenerating.")
        return

    edges: List[Dict[str, str]] = []
    adj: Dict[str, List[str]] = {nid: [] for nid in order}
    for e in raw_edges:
        src = str(e.get("from", ""))
        dst = str(e.get("to", ""))
        if src in nodes_by_id and dst in nodes_by_id and src != dst:
            edges.append({"from": src, "to": dst, "label": str(e.get("label", ""))})
            adj[src].append(dst)

    levels: Dict[str, int] = {order[0]: 0}
    queue = deque([order[0]])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in levels:
                levels[nxt] = levels[cur] + 1
                queue.append(nxt)
    for nid in order:
        if nid not in levels:
            levels[nid] = 1

    layers: Dict[int, List[str]] = {}
    for nid in order:
        layers.setdefault(levels[nid], []).append(nid)

    max_layer_count = max(len(v) for v in layers.values())
    num_layers = max(layers.keys()) + 1

    box_w, box_h, h_gap, v_gap, pad_x, pad_y = 175, 54, 46, 68, 36, 28
    svg_w = max(720, max_layer_count * box_w + (max_layer_count - 1) * h_gap + pad_x * 2)
    svg_h = max(250, num_layers * box_h + (num_layers - 1) * v_gap + pad_y * 2)

    positions: Dict[str, tuple] = {}
    for lvl in sorted(layers.keys()):
        row = layers[lvl]
        row_w = len(row) * box_w + (len(row) - 1) * h_gap
        start_x = (svg_w - row_w) / 2.0
        y = pad_y + lvl * (box_h + v_gap)
        for idx, nid in enumerate(row):
            positions[nid] = (start_x + idx * (box_w + h_gap), y)

    palette = ["#0F172A", "#0F766E", "#1D4ED8", "#EA580C", "#4338CA"]

    svg_edges = []
    for e in edges:
        x1, y1 = positions[e["from"]]
        x2, y2 = positions[e["to"]]
        sx, sy = x1 + box_w / 2, y1 + box_h
        tx, ty = x2 + box_w / 2, y2
        if levels[e["to"]] <= levels[e["from"]]:
            sy = y1 + box_h / 2
            ty = y2 + box_h / 2
            mid_y = sy
        else:
            mid_y = (sy + ty) / 2
        path_d = f"M {sx:.1f} {sy:.1f} C {sx:.1f} {mid_y:.1f}, {tx:.1f} {mid_y:.1f}, {tx:.1f} {ty:.1f}"
        svg_edges.append(
            f'<path d="{path_d}" fill="none" stroke="#64748B" stroke-width="2" marker-end="url(#arrow)" />'
        )
        if e["label"]:
            lx = (sx + tx) / 2
            ly = mid_y - 4
            lbl_esc = html.escape(e["label"][:22])
            svg_edges.append(
                f'<rect x="{lx - 46:.1f}" y="{ly - 11:.1f}" width="92" height="16" rx="6" fill="#F8FAFC" opacity="0.92" />'
                f'<text x="{lx:.1f}" y="{ly + 1:.1f}" text-anchor="middle" font-size="10.5" fill="#334155" font-weight="600">{lbl_esc}</text>'
            )

    svg_nodes = []
    details_map: Dict[str, Dict[str, str]] = {}
    for nid in order:
        x, y = positions[nid]
        node = nodes_by_id[nid]
        color = palette[levels[nid] % len(palette)]
        label_text = node["label"]
        if len(label_text) > 22:
            label_text = label_text[:20] + ".."
        label_esc = html.escape(label_text)
        nid_js = html.escape(nid, quote=True)
        details_map[nid] = {
            "label": node["label"],
            "detail": node["detail"] or "Click other nodes to explore how this concept connects.",
        }
        svg_nodes.append(
            f'<g class="node-group" data-id="{nid_js}" style="cursor:pointer;">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="12" '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="2" />'
            f'<text x="{x + box_w/2:.1f}" y="{y + box_h/2 + 4:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-weight="600" fill="#FFFFFF">{label_esc}</text>'
            f"</g>"
        )

    details_json = json.dumps(details_map)
    default_id = json.dumps(order[0])
    svg_html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 10px;
      background: #f8fafc; color: #0f172a; box-sizing: border-box; }}
    .wrap {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px;
      overflow-x: auto; text-align: center; }}
    .detail-bar {{ margin-top: 10px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px;
      padding: 10px 14px; font-size: 13.5px; line-height: 1.45; color: #1e3a8a; text-align: left; }}
    .node-group:hover rect {{ filter: brightness(1.12); }}
    .hint {{ font-size: 11.5px; color: #64748b; margin-bottom: 6px; text-align: left; }}
  </style>
</head>
<body>
  <div class="hint">Interactive concept map (instant render) - click any node to see its explanation:</div>
  <div class="wrap">
    <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" style="max-width:{svg_w}px;height:auto;">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748B" />
        </marker>
      </defs>
      {"".join(svg_edges)}
      {"".join(svg_nodes)}
    </svg>
  </div>
  <div class="detail-bar" id="detail-bar"></div>
  <script>
    const DETAILS = {details_json};
    const bar = document.getElementById('detail-bar');
    function showNode(id) {{
      const info = DETAILS[id];
      if (!info) return;
      bar.innerHTML = '';
      const strong = document.createElement('strong');
      strong.textContent = info.label + ': ';
      bar.appendChild(strong);
      bar.appendChild(document.createTextNode(info.detail));
    }}
    document.querySelectorAll('.node-group').forEach(g => {{
      g.addEventListener('click', () => showNode(g.getAttribute('data-id')));
    }});
    showNode({default_id});
  </script>
</body>
</html>"""
    components.html(svg_html, height=height, scrolling=True)


def build_markdown_export(data: Dict[str, Any], source_chunks: Dict[str, Dict[str, Any]]) -> str:
    lines: List[str] = [f"# {data.get('title', 'Visual Concept Deconstruction')}", ""]
    simp = data.get("simplified_explanation", {})
    lines += [
        "## 1. Simplified Explanation",
        f"**In one line:** {simp.get('one_liner', '')}",
        "",
        simp.get("detailed_explanation", ""),
        "",
        f"**Analogy:** {simp.get('analogy', '')}",
        "",
        "### Key Terms",
    ]
    for item in simp.get("key_terms", []):
        lines.append(f"- **{item.get('term', '')}:** {item.get('meaning', '')}")

    cmap = data.get("concept_map", {})
    lines += [
        "",
        "## 2. Concept Map (Mermaid)",
        cmap.get("description", ""),
        "",
        "```mermaid",
        build_mermaid_from_graph(cmap),
        "```",
        "",
        "## 3. Step-by-Step Breakdown",
    ]
    for step in data.get("step_by_step", []):
        lines.append(
            f"{step.get('step_number', '-')}. **{step.get('title', '')}** - {step.get('explanation', '')}"
        )

    lines += ["", "## 4. Real-World Examples"]
    for ex in data.get("real_world_examples", []):
        lines.append(f"- **{ex.get('title', '')}:** {ex.get('scenario', '')} *({ex.get('connection', '')})*")

    lines += ["", "## 5. Quiz"]
    for idx, q in enumerate(data.get("quiz", []), start=1):
        lines.append(f"**Q{idx}. {q.get('question', '')}**")
        opts = q.get("options", [])
        for oi, opt in enumerate(opts):
            lines.append(f"- {chr(65 + oi)}) {opt}")
        ans_idx = int(q.get("answer_index", 0))
        ans_letter = chr(65 + ans_idx) if 0 <= ans_idx < len(opts) else "A"
        lines.append(f"*Answer: {ans_letter} - {q.get('explanation', '')}*")
        lines.append("")

    if source_chunks:
        lines += ["", "## References"]
        for sid in data.get("sources_used", []):
            chunk = source_chunks.get(sid)
            if chunk:
                lines.append(f"- [{sid}] Page {chunk['page']}: {chunk['text'][:200]}...")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def handle_llm_error(exc: Exception) -> None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc)
    if code in (401, 403) or "API_KEY_INVALID" in msg or "PERMISSION_DENIED" in msg:
        st.error("Invalid or unauthorized Gemini API key. Check GEMINI_API_KEY in your .env file. "
                 "Create a key at aistudio.google.com/apikey.")
    elif code == 429 or "RESOURCE_EXHAUSTED" in msg:
        st.error("Gemini rate limit or free quota reached (HTTP 429). Wait 30-60 seconds, or switch "
                 "to the Flash-Lite model in the sidebar.")
    elif code == 404 or "NOT_FOUND" in msg:
        st.error("Model not found. Check the model names in MODELS at the top of app.py.")
    elif isinstance(exc, json.JSONDecodeError):
        st.error("The model returned malformed JSON. Please click Deconstruct again.")
    else:
        st.error(f"Gemini API error: {msg}")


# ---------------------------------------------------------------------------
# Tutor and results UI
# ---------------------------------------------------------------------------

def submit_tutor_question(question_text: str, data: Dict[str, Any], api_key: str,
                          model: str, language: str, level: str) -> None:
    if not api_key:
        st.warning("No Gemini API key found. Add GEMINI_API_KEY to your .env file.")
        return
    history = st.session_state.setdefault("tutor_messages", [])
    history.append({"role": "user", "content": question_text})

    meta = st.session_state.get("deconstruction_meta", {})
    index = st.session_state.get("pdf_index") if meta.get("mode") == "pdf" else None

    with st.spinner("Thinking..."):
        try:
            excerpts = None
            pages_cited: List[int] = []
            if index:
                excerpts = search_index(index, api_key, question_text, k=4)
                pages_cited = sorted({c["page"] for c in excerpts})
            reply = call_llm_tutor(api_key, model, data, history, language, level, excerpts)
            if pages_cited:
                reply += "\n\n_Sources from your PDF: " + ", ".join(f"p. {p}" for p in pages_cited) + "_"
            history.append({"role": "assistant", "content": reply})
        except Exception as exc:
            history.pop()
            handle_llm_error(exc)


def render_references(data: Dict[str, Any], source_chunks: Dict[str, Dict[str, Any]]) -> None:
    used = [sid for sid in data.get("sources_used", []) if sid in source_chunks]
    if not used:
        return
    with st.expander(f"References from your PDF ({len(used)} sources)", expanded=True):
        for sid in used:
            chunk = source_chunks[sid]
            st.markdown(f"**[{sid}] Page {chunk['page']}**")
            st.text(chunk["text"][:600] + ("..." if len(chunk["text"]) > 600 else ""))


def render_results(data: Dict[str, Any], api_key: str, model: str, language: str,
                   level: str, source_chunks: Dict[str, Dict[str, Any]]) -> None:
    meta = st.session_state.get("deconstruction_meta", {})
    mode_label = {"text": "Text", "image": "Image", "pdf": "PDF Document"}.get(
        meta.get("mode", "text"), "Concept"
    )
    safe_title = html.escape(str(data.get("title", "Concept Breakdown")))
    safe_lang = html.escape(str(language))
    safe_level = html.escape(str(level))
    safe_mode = html.escape(mode_label)
    safe_model = html.escape(str(model))

    st.markdown(
        f"""
        <div class="result-header-card">
            <div class="result-title">{safe_title}</div>
            <div class="meta-pills">
                <span class="meta-pill">Mode: {safe_mode}</span>
                <span class="meta-pill">Language: {safe_lang}</span>
                <span class="meta-pill">Level: {safe_level}</span>
                <span class="meta-pill">Model: {safe_model}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_exp, tab_map, tab_steps, tab_ex, tab_sim, tab_quiz = st.tabs(
        ["Explanation", "Concept Map", "Step-by-Step", "Examples", "Simulation", "Quiz"]
    )

    with tab_exp:
        simp = data.get("simplified_explanation", {})
        one_liner = html.escape(str(simp.get("one_liner", "N/A")))
        analogy = html.escape(str(simp.get("analogy", "N/A")))

        st.markdown(
            f"""
            <div class="callout-card callout-oneliner">
                <div class="callout-label">One-Line Summary</div>
                <p class="callout-text">{one_liner}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(simp.get("detailed_explanation", ""))

        st.markdown(
            f"""
            <div class="callout-card callout-analogy">
                <div class="callout-label">Everyday Analogy</div>
                <p class="callout-text">{analogy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        terms = simp.get("key_terms", [])
        if terms:
            st.subheader("Key Terms")
            for i in range(0, len(terms), 2):
                cols = st.columns(2)
                for col, t in zip(cols, terms[i:i + 2]):
                    term_name = html.escape(str(t.get("term", "")))
                    term_meaning = html.escape(str(t.get("meaning", "")))
                    with col:
                        st.markdown(
                            f"""
                            <div class="term-card">
                                <div class="term-title">{term_name}</div>
                                <p class="term-meaning">{term_meaning}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                st.write("")
        render_references(data, source_chunks)

    with tab_map:
        cmap = data.get("concept_map", {})
        if cmap.get("description"):
            st.write(cmap["description"])
        render_instant_concept_map(cmap, height=440)
        mermaid_code = build_mermaid_from_graph(cmap)
        if mermaid_code:
            with st.expander("View / Copy Mermaid Diagram Code"):
                st.code(mermaid_code, language="mermaid")

    with tab_steps:
        steps = data.get("step_by_step", [])
        if steps:
            for i, step in enumerate(steps, start=1):
                step_num = html.escape(str(step.get("step_number", i)))
                step_title = html.escape(str(step.get("title", "")))
                step_exp = html.escape(str(step.get("explanation", "")))
                st.markdown(
                    f"""
                    <div class="step-card">
                        <div class="step-badge">{step_num}</div>
                        <div>
                            <div class="step-title">{step_title}</div>
                            <p class="step-body">{step_exp}</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.write("No step-by-step breakdown returned.")

    with tab_ex:
        examples = data.get("real_world_examples", [])
        if examples:
            cols = st.columns(min(3, len(examples)))
            for idx, ex in enumerate(examples):
                ex_title = html.escape(str(ex.get("title", "Example")))
                ex_scenario = html.escape(str(ex.get("scenario", "")))
                ex_conn = html.escape(str(ex.get("connection", "")))
                with cols[idx % len(cols)]:
                    st.markdown(
                        f"""
                        <div class="example-card">
                            <div class="example-title">{ex_title}</div>
                            <p class="example-scenario">{ex_scenario}</p>
                            <div class="example-connection"><strong>Connection:</strong> {ex_conn}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.write("No real-world examples returned.")

    with tab_sim:
        st.write("Generate a custom interactive HTML/JS simulation tailored to this concept.")
        if st.button("Generate Interactive Simulation", type="primary", key="btn_gen_sim"):
            if not api_key:
                st.warning("No Gemini API key found. Add GEMINI_API_KEY to your .env file.")
            else:
                with st.spinner(f"Building interactive simulation with {model}..."):
                    try:
                        st.session_state["simulation_html"] = call_llm_simulation(
                            api_key=api_key,
                            model=model,
                            concept_title=data.get("title", "Concept"),
                            concept_summary=data.get("simplified_explanation", {}).get("detailed_explanation", ""),
                            steps=data.get("step_by_step", []),
                            language=language,
                            level=level,
                        )
                    except Exception as exc:
                        handle_llm_error(exc)

        if st.session_state.get("simulation_html"):
            components.html(st.session_state["simulation_html"], height=520, scrolling=True)
            st.download_button(
                "Download Simulation (HTML)",
                data=st.session_state["simulation_html"],
                file_name="concept_simulation.html",
                mime="text/html",
            )

    with tab_quiz:
        questions = data.get("quiz", [])
        if not questions:
            st.write("No quiz questions returned.")
        else:
            with st.form("concept_quiz_form"):
                user_answers: List[Optional[int]] = []
                for idx, q in enumerate(questions):
                    st.markdown(f"**Q{idx + 1}. {q.get('question', '')}**")
                    opts = q.get("options", [])
                    choice = st.radio(
                        label=f"Select answer for Q{idx + 1}",
                        options=list(range(len(opts))),
                        format_func=lambda i, o=opts: o[i],
                        index=None,
                        key=f"quiz_q_{idx}",
                        label_visibility="collapsed",
                    )
                    user_answers.append(choice)
                    st.write("")
                submitted = st.form_submit_button("Check Answers", type="primary")

            if submitted:
                score = 0
                for idx, q in enumerate(questions):
                    correct_idx = int(q.get("answer_index", 0))
                    opts = q.get("options", [])
                    correct_text = opts[correct_idx] if 0 <= correct_idx < len(opts) else "N/A"
                    picked = user_answers[idx]
                    if picked == correct_idx:
                        score += 1
                        st.success(f"Q{idx + 1}: Correct! - {q.get('explanation', '')}")
                    elif picked is None:
                        st.warning(f"Q{idx + 1}: Not answered. Correct answer: **{correct_text}**. "
                                   f"{q.get('explanation', '')}")
                    else:
                        st.error(f"Q{idx + 1}: Incorrect. Correct answer: **{correct_text}**. "
                                 f"{q.get('explanation', '')}")
                st.metric("Your Score", f"{score} / {len(questions)}")

    st.divider()
    st.subheader("Ask Follow-Up Questions (AI Tutor Chat)")
    is_pdf = bool(source_chunks) or st.session_state.get("deconstruction_meta", {}).get("mode") == "pdf"
    st.write(
        f"Have a doubt about **{data.get('title', 'this concept')}**? Ask in **{language}**."
        + (" Answers will cite page numbers from your PDF." if is_pdf else "")
    )

    qcol1, qcol2, qcol3, qcol4 = st.columns([1, 1, 1, 0.7])
    with qcol1:
        if st.button("Explain even simpler", use_container_width=True, key="qa_simpler"):
            submit_tutor_question("Explain this concept even more simply using a very short example.",
                                  data, api_key, model, language, level)
    with qcol2:
        if st.button("Another example", use_container_width=True, key="qa_example"):
            submit_tutor_question("Give me one more relatable real-world example of this concept.",
                                  data, api_key, model, language, level)
    with qcol3:
        if st.button("Ask me a question", use_container_width=True, key="qa_challenge"):
            submit_tutor_question("Ask me one short practice question to test my understanding (wait for my answer).",
                                  data, api_key, model, language, level)
    with qcol4:
        if st.button("Clear chat", use_container_width=True, key="qa_clear"):
            st.session_state["tutor_messages"] = []
            st.rerun()

    for msg in st.session_state.get("tutor_messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form("tutor_question_form", clear_on_submit=True):
        follow_up = st.text_input(
            "Ask a follow-up question",
            placeholder="e.g., Why does step 2 happen? / Yeh process kaise start hota hai?",
            label_visibility="collapsed",
        )
        ask_clicked = st.form_submit_button("Ask Tutor", type="primary")

    if ask_clicked and follow_up.strip():
        submit_tutor_question(follow_up.strip(), data, api_key, model, language, level)
        st.rerun()

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Study Guide (Markdown)",
            data=build_markdown_export(data, source_chunks),
            file_name="concept_study_guide.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Raw JSON",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name="concept_deconstruction.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">AI Learning Studio</div>
            <h1 class="hero-title">AI Visual Concept Deconstructor</h1>
            <p class="hero-subtitle">
                Turn any topic, paragraph, image, or PDF into simplified explanations, interactive concept maps,
                step-by-step breakdowns, real-world examples, live simulations, quizzes, and an AI tutor —
                in English or Roman Urdu.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    env_key, key_source = get_api_key()

    with st.sidebar:
        st.header("Settings")
        if env_key:
            api_key = env_key  # used server-side only, never placed in a widget
            st.success(f"Gemini key loaded from {key_source}.")
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Add GEMINI_API_KEY to your .env file to skip this. Free key: aistudio.google.com/apikey",
            ).strip()
            if not api_key:
                st.warning("Add GEMINI_API_KEY to your .env file, or paste a key here.")

        st.divider()
        st.subheader("Learning Preferences")
        language = st.selectbox("Output Language", list(LANGUAGES.keys()), index=0)
        level = st.selectbox("Learning Level", LEVELS, index=1)
        model_label = st.selectbox("Model", list(MODELS.keys()), index=0)
        model = MODELS[model_label]
        st.caption(f"Model ID: `{model}` • Embeddings: `{EMBED_MODEL}`")

        st.divider()
        with st.expander("How it works"):
            st.markdown(
                "1. **Choose an input** (Text, Image, or PDF).\n"
                "2. **Pick your language & level** in the sidebar.\n"
                "3. **Click Deconstruct Concept** to generate the full study suite.\n"
                "4. **Explore** the Concept Map, Simulation, Quiz, and AI Tutor."
            )

    with st.container(border=True):
        input_type = st.radio(
            "Choose your input type:",
            ["Text / Paragraph", "Image", "PDF Document"],
            horizontal=True,
        )

        ready = False
        text_payload = ""
        image_bytes: Optional[bytes] = None
        pdf_index: Optional[Dict[str, Any]] = None
        focus = ""

        if input_type == "Text / Paragraph":
            st.caption("Quick try:")
            ex_col1, ex_col2, ex_col3 = st.columns(3)
            with ex_col1:
                if st.button("Photosynthesis", use_container_width=True, key="ex_photo"):
                    st.session_state["text_input_box"] = "Photosynthesis: how plants convert sunlight, water, and CO2 into glucose and oxygen."
            with ex_col2:
                if st.button("Newton's Third Law", use_container_width=True, key="ex_newton"):
                    st.session_state["text_input_box"] = "Newton's Third Law of Motion: for every action, there is an equal and opposite reaction."
            with ex_col3:
                if st.button("How Neural Networks Learn", use_container_width=True, key="ex_nn"):
                    st.session_state["text_input_box"] = "How artificial neural networks learn using forward propagation, loss functions, and backpropagation."

            text_payload = st.text_area(
                "Enter a topic, question, or full paragraph to deconstruct",
                placeholder="e.g., Photosynthesis, Newton's Third Law, ya koi bhi paragraph paste karein...",
                height=140,
                key="text_input_box",
            )
            ready = bool(text_payload.strip())

        elif input_type == "Image":
            uploaded_img = st.file_uploader(
                "Upload a diagram, textbook page, chart, or screenshot",
                type=["jpg", "jpeg", "png", "webp"],
            )
            extra_note = st.text_input("Optional focus note",
                                       placeholder="e.g., Focus on explaining the cycle in the diagram")
            if uploaded_img is not None:
                st.image(uploaded_img, caption="Uploaded Image", use_container_width=True)
                image_bytes = encode_image_to_jpeg_bytes(uploaded_img)
                text_payload = extra_note
                ready = True

        elif input_type == "PDF Document":
            uploaded_pdf = st.file_uploader("Upload a PDF document", type=["pdf"])
            focus = st.text_input(
                "What do you want to learn from this PDF? (optional)",
                placeholder="e.g., Explain chapter 3 / only the formulas / the main argument",
            )
            if uploaded_pdf is not None:
                try:
                    with st.spinner("Reading and indexing the PDF..."):
                        pdf_index = build_pdf_index(api_key, uploaded_pdf.getvalue(), uploaded_pdf.name)
                    if pdf_index["text_pages"] == 0:
                        st.warning(
                            "No readable text found in this PDF (it may be scanned images). "
                            "Try the Image input option with page screenshots instead."
                        )
                    else:
                        search_mode = "semantic search" if pdf_index["embeddings"] is not None else "keyword search"
                        st.caption(
                            f"Indexed {pdf_index['text_pages']} of {pdf_index['total_pages']} page(s) "
                            f"into {len(pdf_index['chunks'])} chunks ({search_mode})."
                        )
                        if pdf_index.get("embed_error"):
                            st.info("Semantic search was unavailable, so keyword search is being used. "
                                    f"Reason: {pdf_index['embed_error'][:200]}")
                        ready = True
                except Exception as exc:
                    st.error(f"Could not read PDF: {exc}")

    if st.button("Deconstruct Concept", type="primary", disabled=not ready, use_container_width=True):
        if not api_key:
            st.warning("No Gemini API key found. Add GEMINI_API_KEY to your .env file.")
        else:
            with st.spinner(f"Deconstructing with {model} ({language})..."):
                try:
                    source_chunks: Dict[str, Dict[str, Any]] = {}
                    if input_type == "PDF Document" and pdf_index:
                        excerpts = gather_excerpts(pdf_index, api_key, focus)
                        source_chunks = {f"S{c['id']}": c for c in excerpts}
                        result = run_deconstruction(
                            api_key, model, language, level,
                            pdf_excerpts=excerpts,
                            doc_name=pdf_index["name"],
                            total_pages=pdf_index["total_pages"],
                            focus=focus,
                        )
                        mode = "pdf"
                    else:
                        result = run_deconstruction(
                            api_key, model, language, level,
                            text_input=text_payload,
                            image_bytes=image_bytes,
                        )
                        mode = "image" if image_bytes else "text"

                    st.session_state["deconstruction_result"] = result
                    st.session_state["deconstruction_meta"] = {
                        "language": language,
                        "level": level,
                        "model": model,
                        "mode": mode,
                        "source_chunks": source_chunks,
                    }
                    st.session_state.pop("simulation_html", None)
                    st.session_state["tutor_messages"] = []
                    for k in list(st.session_state.keys()):
                        if k.startswith("quiz_q_"):
                            del st.session_state[k]
                except Exception as exc:
                    handle_llm_error(exc)

    if "deconstruction_result" in st.session_state:
        meta = st.session_state.get(
            "deconstruction_meta",
            {"language": language, "level": level, "model": model, "mode": "text", "source_chunks": {}},
        )
        render_results(
            data=st.session_state["deconstruction_result"],
            api_key=api_key,
            model=meta.get("model", model),
            language=meta["language"],
            level=meta["level"],
            source_chunks=meta.get("source_chunks", {}),
        )


if __name__ == "__main__":
    main()