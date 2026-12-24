"""Glue: ingestion (load -> split -> embed -> store) and answering (retrieve -> Gemini)."""
import re
from pathlib import Path

from src.config import DATA_DIR, GEMINI_MODEL, GOOGLE_API_KEY, MAX_DISTANCE, MAX_HISTORY_MESSAGES
from src.document_loader import SUPPORTED, infer_metadata, load_file
from src.prompt_template import REWRITE_PROMPT, SYSTEM_PROMPT, build_prompt
from src.retriever import retrieve
from src.text_splitter import HOTEL_NAMES, split_pages
from src.vector_store import add_chunks

NOT_AVAILABLE = "Sorry, that information is not available in the hotel's knowledge base."
GREETING = re.compile(r"^\s*(hi+|hello+|hey+|good\s+(morning|afternoon|evening)|namaste)\s*[!.?]*\s*$", re.I)
THANKS = re.compile(r"^\s*(thanks?|thank\s+you|thx|ok(ay)?|bye)\s*[!.?]*\s*$", re.I)
GREETING_REPLY = ("Hello! I can answer questions about the hotel, for example check-in times, rooms, "
                  "amenities, restaurants and policies. What would you like to know?")
THANKS_REPLY = "You're welcome! Let me know if you need anything else."

# Property isolation guard: a question naming another property is answered by code, not by the LLM.
PROPERTY_ALIASES = {
    "chennai": r"chennai|madras",
    "bangalore": r"bangalore|bengaluru",
    "mumbai": r"mumbai|bombay",
}


def other_properties(text, hotel_id):
    """Properties named in `text` that are NOT the selected one ([] in compare-all mode)."""
    if hotel_id == "all":
        return []
    found = [h for h, pat in PROPERTY_ALIASES.items() if re.search(rf"\b({pat})\b", text, re.I)]
    return [h for h in found if h != hotel_id]


def switch_message(others, hotel_id):
    names = " / ".join(HOTEL_NAMES[h] for h in others)
    return (f"That is outside the selected property ({HOTEL_NAMES.get(hotel_id, hotel_id)}). "
            f"Please switch the Property selector to {names}, or choose 'Compare all properties' to compare them.")


# Follow-up detection: only these questions pay for an extra rewrite call.
FOLLOW_UP_START = re.compile(r"^\s*(and|also|what about|how about|then|so|but)\b", re.I)
PRONOUNS = re.compile(r"\b(it|its|that|this|there|they|them|those|these|same|one)\b", re.I)


def needs_rewrite(question):
    q = question.strip()
    return bool(FOLLOW_UP_START.match(q) or PRONOUNS.search(q) or len(q.split()) <= 2)


def rewrite_query(question, history):
    """Turn a follow-up ('And checkout?') into a standalone search query.
    The result is ONLY a search string: access filters never come from history or from this output."""
    convo = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                      for m in history[-MAX_HISTORY_MESSAGES:])
    try:
        from google.genai import types
        resp = _gemini().models.generate_content(
            model=GEMINI_MODEL,
            contents=REWRITE_PROMPT.format(conversation=convo, question=question),
            config=types.GenerateContentConfig(temperature=0.1),
        )
        out = (resp.text or "").strip().strip('"')
        if not out or "\n" in out or len(out) > 300:   # sanity check, else keep original
            return question
        return out
    except Exception:
        return question  # never break the chat because of the rewriter


def ingest_file(path):
    path = Path(path)
    status = {"file": path.name, "status": "ok", "added": 0, "skipped": 0, "error": ""}
    try:
        chunks = split_pages(load_file(path), infer_metadata(path))
        status["added"], status["skipped"] = add_chunks(chunks)
    except Exception as e:  # corrupt / empty / unsupported -> report, don't crash
        status.update(status="error", error=str(e))
    return status


def ingest_folder(data_dir=DATA_DIR):
    results = []
    for p in sorted(Path(data_dir).rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            if p.suffix.lower() in SUPPORTED:
                results.append(ingest_file(p))
            else:
                results.append({"file": p.name, "status": "error", "added": 0, "skipped": 0,
                                "error": "unsupported file type"})
    return results


_client = None


def _gemini():
    global _client
    if _client is None:
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY not found. Create a .env file (copy .env.example) and add your key.")
        from google import genai
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def _result(answer_text, sources, best=None, llm_called=False, rewritten=None):
    return {"answer": answer_text, "sources": sources, "best_distance": best,
            "llm_called": llm_called, "rewritten_query": rewritten}


def answer(question, role, hotel_id, history=None):
    """history: recent [{"role","content"}] of THIS role/property chat only (used just to resolve follow-ups).
    Returns answer, sources (already role/property filtered), best_distance, llm_called, rewritten_query."""
    if not question.strip():
        return _result("Please type a question.", [])
    if GREETING.match(question):        # no search, no API call
        return _result(GREETING_REPLY, [])
    if THANKS.match(question):
        return _result(THANKS_REPLY, [])
    others = other_properties(question, hotel_id)
    if others:                                     # no search, no API call
        return _result(switch_message(others, hotel_id), [])
    search_q, rewrote = question, False
    if history and needs_rewrite(question):        # memory: resolve follow-ups before searching
        search_q, rewrote = rewrite_query(question, history), True
    shown_rewrite = search_q if search_q != question else None
    others = other_properties(search_q, hotel_id)  # rewritten query might name another property
    if others:
        return _result(switch_message(others, hotel_id), [], None, rewrote, shown_rewrite)
    chunks = retrieve(search_q, role, hotel_id)    # filter uses the UI role/property, never history
    best = chunks[0]["distance"] if chunks else None
    if not chunks or best > MAX_DISTANCE:   # off-topic: skip the LLM call entirely
        return _result(NOT_AVAILABLE, [], best, rewrote, shown_rewrite)
    try:
        from google.genai import types
        resp = _gemini().models.generate_content(
            model=GEMINI_MODEL,
            contents=build_prompt(search_q, chunks, hotel_id),
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1),
        )
        text = (resp.text or "").strip() or NOT_AVAILABLE
    except Exception as e:
        return _result(f"Error talking to Gemini: {e}", chunks, best, True, shown_rewrite)
    if text.startswith("Sorry, that information is not available"):
        chunks = []                      # nothing useful to cite
    return _result(text, chunks, best, True, shown_rewrite)
