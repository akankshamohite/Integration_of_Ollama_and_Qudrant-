import os
import requests
import json
import re
import unicodedata
from search import search_collection

# ---------------- Guardrails ----------------
DANGEROUS_TOKENS = [
    r"(?i)\bdrop\s+table\b", r"(?i)\btruncate\s+table\b",
    r"(?i)\binsert\s+into\b", r"(?i)\bupdate\s+\w+\s+set\b",
    r"(?i)\bdelete\s+from\b", r"(?i)\bselect\s+.*\bfrom\b",
    r"(?i);\s*--", r"(?i)or\s+1=1", r"(?i)union\s+select",
    r"(?i)\brm\s+-rf\b", r"(?i)\bchmod\b", r"(?i)\bchown\b",
]
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0B-\x1F\x7F]")

EDU_KEYWORDS = r"""
(admission|admissions|eligibility|application|apply|deadline|fees?|tuition|scholarship|
syllabus|course|semester|exam|examination|result|revaluation|marks?|grade|
timetable|schedule|class|lecture|assignment|project|internship|
placement|package|campus|library|hostel|department|faculty|counselling|
enrol+ment|registration|id card|transcript|convocation|certificate|
college|university|merit list|previous question paper|statistics)
"""
EDU_RE = re.compile(EDU_KEYWORDS, re.IGNORECASE | re.VERBOSE)


def sanitize(text: str) -> str:
    """Normalize text and remove control characters."""
    text = unicodedata.normalize("NFC", text)
    text = CTRL_CHARS_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_dangerous_tokens(text: str) -> bool:
    return any(re.search(pat, text) for pat in DANGEROUS_TOKENS)


def enforce_student_guardrails(question: str) -> str:
    """Validate and filter student queries."""
    q = sanitize(question)

    if not q or len(q) < 3:
        raise ValueError("⚠️ Question is too short or empty.")

    if len(q) > 1000:
        raise ValueError("⚠️ Student queries must be ≤ 1000 characters.")

    if contains_dangerous_tokens(q):
        raise ValueError("⚠️ Blocked: unsafe tokens detected.")

    if not EDU_RE.search(q):
        raise ValueError("⚠️ I can only answer student queries related to admissions, exams, timetables, placements, hostel, library, or fees. Please ask me about your college-related queries.")

    return q
# ------------------------------------------------------


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:1b")


def build_context(snippets):
    """Format retrieved database snippets into context for the model."""
    ctx_lines = []
    for i, hit in enumerate(snippets, start=1):
        text = hit.payload.get("text", "").replace("\n", " ").strip()
        ctx_lines.append(f"[{i}] {text}")
    return "\n\n".join(ctx_lines)


def ask_ollama_with_context(query, context_text):
    """Send query + context to Ollama model and stream response."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant for university students. "
                "Answer ONLY from the given context. If the context doesn’t contain the answer, say 'I could not find this information in the provided documents.'"
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer clearly and concisely:"
        }
    ]

    data = {"model": OLLAMA_MODEL, "messages": messages, "stream": True}
    headers = {"Content-Type": "application/json"}

    response_text = ""
    try:
        with requests.post(OLLAMA_URL, headers=headers, json=data, stream=True, timeout=120) as resp:
            for line in resp.iter_lines():
                if line:
                    try:
                        part = json.loads(line.decode("utf-8"))
                        text_part = part.get("message", {}).get("content", "")
                        response_text += text_part
                    except Exception:
                        pass
    except Exception as e:
        return f"⚠️ Error contacting model: {e}"

    return response_text.strip()


def interactive():
    """Interactive RAG chatbot loop."""
    print("🎓 RAG Chat for Students (type 'exit' to quit)")
    while True:
        q = input("Student: ").strip()
        if q.lower() in ("exit", "quit"):
            break

        try:
            clean_q = enforce_student_guardrails(q)
        except ValueError as e:
            print(str(e))
            continue

        hits = search_collection(clean_q, top_k=4)
        if not hits:
            print("⚠️ No results found in DB. Asking model without context...")
            answer = ask_ollama_with_context(clean_q, "")
        else:
            context = build_context(hits)
            answer = ask_ollama_with_context(clean_q, context)

        print("\nAssistant:", answer, "\n")


if __name__ == "__main__":
    interactive()
