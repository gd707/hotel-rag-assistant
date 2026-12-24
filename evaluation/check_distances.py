"""Prints the best retrieval distance for every test question and some off-topic ones.
No Gemini calls, so it is free and fast. Stop Streamlit first.
Usage (project root):  python evaluation/check_distances.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MAX_DISTANCE  # noqa: E402
from src.rag_pipeline import ingest_folder  # noqa: E402
from src.retriever import retrieve  # noqa: E402
from src.vector_store import count  # noqa: E402

tests = json.loads((Path(__file__).parent / "test_questions.json").read_text(encoding="utf-8"))
OFF = ["who is messi?", "What is the hotel's stock market performance?", "What is the capital of France?",
       "Tell me a joke", "How do I cook pasta?", "What is the weather in Delhi?",
       "Who won the cricket world cup?", "Write a python program"]

if count() == 0:
    ingest_folder()


def best(q, role, hotel):
    ch = retrieve(q, role, hotel)
    return ch[0]["distance"] if ch else None


on = []
for t in tests:
    if t["expected_source"] == "(none)":
        continue
    on.append((best(t["question"], t["role"], t["hotel_id"]), t["question"], t["role"], t["hotel_id"]))
off = [(best(q, "guest", "chennai"), q) for q in OFF]

print(f"Current MAX_DISTANCE = {MAX_DISTANCE}\n")
print("ON-TOPIC questions (should be allowed), highest distance first:")
for d, q, r, h in sorted(on, key=lambda x: -x[0]):
    print(f"  {d:.2f}  {'BLOCKED' if d > MAX_DISTANCE else 'ok     '}  [{r}/{h}] {q}")
print("\nOFF-TOPIC questions (should be blocked), lowest distance first:")
for d, q in sorted(off):
    print(f"  {d:.2f}  {'blocked' if d > MAX_DISTANCE else 'NOT BLOCKED'}  {q}")

worst_on, best_off = max(d for d, *_ in on), min(d for d, _ in off)
print(f"\nHighest on-topic distance : {worst_on:.2f}")
print(f"Lowest off-topic distance : {best_off:.2f}")
if worst_on < best_off:
    print(f"Clean gap. Suggested MAX_DISTANCE = {(worst_on + best_off) / 2:.2f}")
else:
    print("The ranges OVERLAP: a single cut-off cannot separate them (chunking should be improved).")
