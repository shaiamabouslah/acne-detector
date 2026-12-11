"""Offline build step for the document-grounded knowledge base.

Reads every PDF/.txt/.md file in kb_sources/, splits it into overlapping
text chunks, embeds each chunk with a multilingual sentence-transformer, and
writes the result to kb_index/ (chunks.json + embeddings.npy). rag.py loads
that index at startup to ground chat answers in real source material instead
of only the hand-written knowledge_base.json entries.

Run after adding or changing files in kb_sources/:
    python ingest_kb.py
"""
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

SOURCES_DIR = Path(__file__).parent / "kb_sources"
INDEX_DIR = Path(__file__).parent / "kb_index"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def _extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk(text: str, size: int, overlap: int) -> list[str]:
    # split on markdown headings first so a chunk never crosses a section
    # boundary, and keep each section's heading attached to every chunk
    # drawn from it - otherwise a heading like "## Pores dilatés" can end up
    # orphaned at the tail of the PREVIOUS section's chunk while that
    # section's own body text loses its topic context, which badly hurts
    # semantic retrieval for that topic.
    sections = re.split(r"\n(?=#{1,6}\s)", text.strip())
    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        lines = section.split("\n", 1)
        if lines[0].lstrip().startswith("#"):
            heading, body = lines[0].strip(), (lines[1] if len(lines) > 1 else "")
        else:
            heading, body = "", section

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for para in paragraphs:
            piece = f"{heading}\n{para}".strip() if heading else para
            if len(buf) + len(piece) + 1 <= size:
                buf = f"{buf}\n{para}".strip() if buf else piece
                continue
            if buf:
                chunks.append(buf)
            if len(piece) <= size:
                buf = piece
            else:
                for i in range(0, len(para), size - overlap):
                    window = para[i:i + size]
                    chunks.append(f"{heading}\n{window}".strip() if heading else window)
                buf = ""
        if buf:
            chunks.append(buf)
    return [c for c in chunks if len(c) > 40]  # drop near-empty scraps (headers, page numbers)


def main():
    files = sorted(p for p in SOURCES_DIR.iterdir() if p.suffix.lower() in (".pdf", ".txt", ".md"))
    if not files:
        print(f"No source files found in {SOURCES_DIR}. Add PDFs/.txt/.md there first.")
        return

    print(f"Loading embedding model {EMBEDDING_MODEL} (first run downloads it)...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    records = []
    for path in files:
        text = _extract_text(path)
        chunks = _chunk(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk in chunks:
            records.append({"source": path.name, "text": chunk})
        print(f"  {path.name}: {len(chunks)} chunks")

    if not records:
        print("No usable text extracted from the source files.")
        return

    embeddings = model.encode([r["text"] for r in records], normalize_embeddings=True, show_progress_bar=True)

    INDEX_DIR.mkdir(exist_ok=True)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(INDEX_DIR / "embeddings.npy", embeddings.astype(np.float32))
    (INDEX_DIR / "model.txt").write_text(EMBEDDING_MODEL, encoding="utf-8")
    print(f"Wrote {len(records)} chunks from {len(files)} file(s) to {INDEX_DIR}")


if __name__ == "__main__":
    main()
