"""Local secondary library: your own PDFs / Markdown / text notes, kept apart from the corpus.

Documents are stored page by page, in small chunks, in ``data/local/secondary.sqlite`` which is
git-ignored (copyrighted papers must never be committed). The corpus database is never touched.
Citations to this library use ``[S:<doc_id>:p<page> "<quote>"]`` and are verified by
:mod:`ddj_workbench.verifier` against the stored page text.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SECONDARY_DB = ROOT / "data" / "local" / "secondary.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS secondary_docs(
  doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, author TEXT, source_path TEXT NOT NULL,
  sha256 TEXT NOT NULL, page_count INTEGER NOT NULL, added_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS secondary_chunks(
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL REFERENCES secondary_docs(doc_id) ON DELETE CASCADE,
  page INTEGER NOT NULL, chunk_index INTEGER NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_sec_chunk_doc ON secondary_chunks(doc_id, page, chunk_index);
"""
DOC_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
SUPPORTED = (".pdf", ".md", ".markdown", ".txt")
CHUNK_CHARS = 700


class SecondaryError(ValueError):
    pass


def connect(db_path: str | Path = DEFAULT_SECONDARY_DB) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:48]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extract_pdf_pages(path: Path) -> list[str]:
    """Page texts via ``pypdf``; falls back to PyMuPDF (``fitz``) when pypdf fails or finds no text."""
    pages: list[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception:
        pages = []
    if not any(p.strip() for p in pages):
        try:
            import fitz  # PyMuPDF

            with fitz.open(str(path)) as doc:
                pages = [page.get_text() or "" for page in doc]
        except Exception as exc:
            if not pages:
                raise SecondaryError(f"could not read PDF {Path(path).name}: {exc}") from exc
    return pages


def extract_text_pages(data: bytes) -> list[str]:
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.split("\f") if "\f" in text else [text]


def chunk_text(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-aware chunks of at most ~``limit`` characters (a long paragraph is cut at sentence ends)."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= limit:
            pieces.append(p)
            continue
        cur = ""
        for s in re.split(r"(?<=[.!?。！？])\s*", p):
            while len(s) > limit:
                if cur:
                    pieces.append(cur)
                    cur = ""
                pieces.append(s[:limit])
                s = s[limit:]
            if len(cur) + len(s) + 1 > limit and cur:
                pieces.append(cur)
                cur = s
            else:
                cur = (cur + " " + s).strip()
        if cur:
            pieces.append(cur)
    out: list[str] = []
    cur = ""
    for p in pieces:  # merge tiny neighbours
        if cur and len(cur) + len(p) + 1 <= limit:
            cur = cur + "\n" + p
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# Library operations
# ---------------------------------------------------------------------------
def _title_from(path: Path, pages: list[str]) -> str:
    if path.suffix.lower() in (".md", ".markdown"):
        for line in (pages[0] if pages else "").splitlines():
            m = re.match(r"^\s*#\s+(.+)$", line)
            if m:
                return m.group(1).strip()
    return path.stem


def add_document(path: str | Path, db_path: str | Path = DEFAULT_SECONDARY_DB, *, title: str | None = None,
                 author: str | None = None, doc_id: str | None = None, data: bytes | None = None) -> dict:
    """Ingest one file (or, with ``data``, uploaded bytes that merely carry that file name).

    Idempotent: same ``doc_id`` + same SHA-256 is a no-op (``status='unchanged'``); the same SHA-256
    under another id returns the existing document (``'duplicate'``); the same id with new content
    replaces the document (``'updated'``).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise SecondaryError(f"unsupported file type {suffix!r}; use one of {', '.join(SUPPORTED)}")
    uploaded = data is not None  # uploaded bytes: never read ``path`` from disk
    if data is None:
        data = path.read_bytes()
    sha = sha256_bytes(data)
    if suffix == ".pdf":
        if uploaded:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(data)
            try:
                pages = extract_pdf_pages(Path(tmp.name))
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        else:
            pages = extract_pdf_pages(path)
    else:
        pages = extract_text_pages(data)
    if not any(p.strip() for p in pages):
        raise SecondaryError(f"{path.name} contains no extractable text")
    if doc_id is None or doc_id == "":
        doc_id = slugify(path.stem) or f"doc-{sha[:8]}"
    elif not DOC_ID_RE.fullmatch(doc_id):
        raise SecondaryError(f"invalid doc_id {doc_id!r}: use letters, digits, '.', '_' or '-' "
                             "(start with a letter or digit, at most 128 characters)")
    title = title or _title_from(path, pages)
    conn = connect(db_path)
    try:
        existing = conn.execute("SELECT doc_id, sha256 FROM secondary_docs WHERE doc_id=?", (doc_id,)).fetchone()
        if existing and existing[1] == sha:
            return {**get_document(conn, doc_id), "status": "unchanged"}
        dup = conn.execute("SELECT doc_id FROM secondary_docs WHERE sha256=? AND doc_id<>?", (sha, doc_id)).fetchone()
        if dup:
            return {**get_document(conn, dup[0]), "status": "duplicate"}
        status = "updated" if existing else "added"
        added = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with conn:
            if existing:
                conn.execute("DELETE FROM secondary_docs WHERE doc_id=?", (doc_id,))  # cascades to chunks
            conn.execute("INSERT INTO secondary_docs VALUES (?,?,?,?,?,?,?)",
                         (doc_id, title, author, path.name if uploaded else str(path), sha, len(pages), added))
            for pno, ptext in enumerate(pages, start=1):
                for ci, ctext in enumerate(chunk_text(ptext)):
                    conn.execute("INSERT INTO secondary_chunks VALUES (?,?,?,?,?)",
                                 (f"{doc_id}:p{pno}:c{ci}", doc_id, pno, ci, ctext))
        return {**get_document(conn, doc_id), "status": status}
    finally:
        conn.close()


def get_document(conn: sqlite3.Connection, doc_id: str) -> dict:
    row = conn.execute("SELECT doc_id,title,author,source_path,sha256,page_count,added_at FROM secondary_docs "
                       "WHERE doc_id=?", (doc_id,)).fetchone()
    if row is None:
        raise KeyError(doc_id)
    n = conn.execute("SELECT COUNT(*) FROM secondary_chunks WHERE doc_id=?", (doc_id,)).fetchone()[0]
    keys = ("doc_id", "title", "author", "source_path", "sha256", "page_count", "added_at")
    return {**dict(zip(keys, row)), "n_chunks": n}


def list_documents(db_path: str | Path = DEFAULT_SECONDARY_DB) -> list[dict]:
    if not Path(db_path).exists():
        return []
    conn = connect(db_path)
    try:
        ids = [r[0] for r in conn.execute("SELECT doc_id FROM secondary_docs ORDER BY doc_id")]
        return [get_document(conn, i) for i in ids]
    finally:
        conn.close()


def delete_document(doc_id: str, db_path: str | Path = DEFAULT_SECONDARY_DB) -> bool:
    if not Path(db_path).exists():
        return False
    conn = connect(db_path)
    try:
        with conn:
            cur = conn.execute("DELETE FROM secondary_docs WHERE doc_id=?", (doc_id,))
        return cur.rowcount > 0
    finally:
        conn.close()


def load_chunks(db_path: str | Path | None) -> list[dict]:
    """All chunks in a stable order (used by the retriever)."""
    if not db_path or not Path(db_path).exists():
        return []
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT c.chunk_id, c.doc_id, d.title, c.page, c.chunk_index, c.text FROM secondary_chunks c "
            "JOIN secondary_docs d USING(doc_id) ORDER BY c.doc_id, c.page, c.chunk_index").fetchall()
    finally:
        conn.close()
    keys = ("chunk_id", "doc_id", "title", "page", "chunk_index", "text")
    return [dict(zip(keys, r)) for r in rows]


def signature(db_path: str | Path | None) -> tuple | None:
    """Cheap change detector for the retriever's / verifier's cached state."""
    if not db_path or not Path(db_path).exists():
        return None
    st = Path(db_path).stat()
    return (st.st_mtime_ns, st.st_size)
