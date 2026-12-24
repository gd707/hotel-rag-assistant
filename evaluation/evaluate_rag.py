"""Run all test questions and save results to evaluation/results.csv.
Usage (from project root):  python evaluation/evaluate_rag.py"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rag_pipeline import answer, ingest_folder  # noqa: E402
from src.vector_store import count  # noqa: E402

here = Path(__file__).parent
tests = json.loads((here / "test_questions.json").read_text(encoding="utf-8"))
if count() == 0:
    ingest_folder()

rows, hits, scored = [], 0, 0
for t in tests:
    res = answer(t["question"], t["role"], t["hotel_id"])
    files = [c["metadata"]["source"] for c in res["sources"]]
    exp = t["expected_source"]
    if exp == "(BLOCKED)":
        ok = "employee_guidelines.pdf" not in files          # guest must NOT get SOP
    elif exp == "(none)":
        ok = None                                             # out-of-scope: check answer manually
    else:
        ok = any(f in exp for f in files)                     # expected file was retrieved
    if ok is not None:
        scored += 1
        hits += int(ok)
    rows.append({"id": t["id"], "role": t["role"], "hotel": t["hotel_id"], "question": t["question"],
                 "expected_source": exp, "retrieved_files": "; ".join(files),
                 "retrieval_ok": ok, "best_distance": None if res["best_distance"] is None else round(res["best_distance"], 2), "llm_called": res["llm_called"], "answer": res["answer"].replace("\n", " ")})
    print(f"{t['id']:>2}. ok={ok}  {t['question']}")
    print(f"      best_distance={rows[-1]['best_distance']}  llm_called={res['llm_called']}")
    if res["llm_called"]:
        time.sleep(5)  # stay under free-tier rate limits

with open(here / "results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"\nLLM calls: {sum(r['llm_called'] for r in rows)}/{len(rows)}")
print(f"Retrieval accuracy: {hits}/{scored}  -> saved evaluation/results.csv")
