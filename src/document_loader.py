"""Load PDF / DOCX / TXT into page-level text, and work out each file's metadata."""
import json
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.config import BASE_DIR, DATA_DIR

SUPPORTED = {".pdf", ".docx", ".txt"}


class LoaderError(Exception):
    pass


def _pdf_pages(path):
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            rows_text = []
            try:  # table extraction (room prices, restaurant menus)
                for tbl in page.find_tables().tables:
                    for row in tbl.extract():
                        rows_text.append(" | ".join((c or "").strip() for c in row))
            except Exception:
                pass
            if rows_text:
                text += "\n\nTable rows:\n" + "\n".join(rows_text)
            if text.strip():
                pages.append({"text": text, "page": i})
    return pages


def _docx_pages(path):
    doc = Document(path)
    blocks = []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            t = Paragraph(child, doc).text.strip()
            if t:
                blocks.append(t)
        elif child.tag.endswith("}tbl"):
            rows = [" | ".join(c.text.strip() for c in r.cells) for r in Table(child, doc).rows]
            blocks.append("\n".join(rows))
    text = "\n\n".join(blocks)
    return [{"text": text, "page": 1}] if text.strip() else []  # DOCX has no real pages


def _txt_pages(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return [{"text": text, "page": 1}] if text.strip() else []


def load_file(path):
    """Return [{'text':..., 'page':...}]. Raises LoaderError for bad/empty/unsupported files."""
    path = Path(path)
    ext = path.suffix.lower()
    if not path.exists() or path.stat().st_size == 0:
        raise LoaderError("file is missing or empty")
    if ext not in SUPPORTED:
        raise LoaderError(f"unsupported file type: {ext}")
    try:
        pages = {".pdf": _pdf_pages, ".docx": _docx_pages, ".txt": _txt_pages}[ext](path)
    except Exception as e:
        raise LoaderError(f"could not read file (corrupt?): {e}")
    if not pages:
        raise LoaderError("no extractable text found")
    return pages


def _manifest():
    p = DATA_DIR / "manifest.json"
    if not p.exists():
        return {}
    return {m["path"]: m for m in json.loads(p.read_text(encoding="utf-8"))}


def infer_metadata(path):
    """hotel_id / doc_type / access_level: from manifest.json, else from folder name."""
    path = Path(path).resolve()
    try:
        rel = path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        rel = path.name
    m = _manifest().get(rel)
    if m:
        return {"hotel_id": m["hotel_id"], "doc_type": m["doc_type"],
                "access_level": m["access_level"], "source": path.name, "path": rel}
    folder = path.parent.name.lower()
    if folder == "employee_sop":
        hotel, access = "all", "employee"
    else:
        hotel, access = folder, "guest"
    return {"hotel_id": hotel, "doc_type": path.stem, "access_level": access,
            "source": path.name, "path": rel}
