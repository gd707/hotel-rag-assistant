"""ChromaDB persistent store (saved in vector_db/, reloaded automatically on next run)."""
import hashlib

import chromadb

from src.config import COLLECTION, VECTOR_DIR
from src.embedding import embed_texts

_client = None


def _col():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    return _client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _chunk_id(c):
    raw = f"{c['metadata']['path']}|{c['metadata']['page']}|{c['text']}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def add_chunks(chunks, batch=64):
    """Add only chunks not already stored (duplicate uploads are skipped, not re-embedded)."""
    col = _col()
    added = skipped = 0
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        ids = [_chunk_id(c) for c in part]
        existing = set(col.get(ids=ids)["ids"])
        new = [(cid, c) for cid, c in zip(ids, part) if cid not in existing]
        skipped += len(part) - len(new)
        if new:
            texts = [c["text"] for _, c in new]
            col.add(ids=[cid for cid, _ in new], documents=texts,
                    embeddings=embed_texts(texts), metadatas=[c["metadata"] for _, c in new])
            added += len(new)
    return added, skipped


def search(query, where, k):
    col = _col()
    res = col.query(query_embeddings=embed_texts([query]), n_results=k, where=where)
    out = []
    for i in range(len(res["ids"][0])):
        out.append({"id": res["ids"][0][i], "text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i], "distance": res["distances"][0][i]})
    return out


def count():
    return _col().count()


def reset():
    global _client
    _col()
    _client.delete_collection(COLLECTION)
