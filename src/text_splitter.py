"""Chunking: recursive splitter, ~800 chars with 150 overlap, metadata kept on every chunk."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE

HOTEL_NAMES = {
    "chennai": "Grand Horizon Chennai",
    "bangalore": "Grand Horizon Bangalore",
    "mumbai": "Grand Horizon Mumbai",
    "all": "All Grand Horizon properties",
}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def split_pages(pages, base_meta):
    """pages -> [{'text', 'metadata'}]. Each chunk starts with a header naming the hotel
    and document, so 'Chennai check-in' can never be confused with another property."""
    header = f"[{HOTEL_NAMES.get(base_meta['hotel_id'], base_meta['hotel_id'])} | {base_meta['doc_type']}]"
    chunks = []
    for p in pages:
        for piece in _splitter.split_text(p["text"]):
            chunks.append({"text": f"{header}\n{piece}",
                           "metadata": {**base_meta, "page": p["page"]}})
    return chunks
