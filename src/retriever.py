from src.access_control import build_filter, is_allowed
from src.config import HOTELS, TOP_K
from src.vector_store import search


def retrieve(query, role, hotel_id, k=TOP_K):
    """hotel_id='all' -> compare mode: search each property separately so data never gets mixed."""
    hotels, per = (HOTELS, 3) if hotel_id == "all" else ([hotel_id], k)
    seen, results = set(), []
    for h in hotels:
        for r in search(query, build_filter(role, h), per):
            if r["id"] in seen or not is_allowed(r["metadata"], role, h):
                continue
            seen.add(r["id"])
            results.append(r)
    return sorted(results, key=lambda r: r["distance"])
