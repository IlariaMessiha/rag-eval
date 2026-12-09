"""Read every document, chunk it, embed it, store it in pgvector.

Usage:  python -m app.ingest [--config configs/base.yaml]
Safe to re-run: it replaces the chunks for this config's index.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .chunking import Chunk, chunk_text
from .config import ROOT, Config, load_config
from .db import connect, init_schema
from .embed import embed_texts


def list_docs(cfg: Config) -> list[Path]:
    docs_dir = ROOT / cfg.paths.docs_dir
    return sorted(docs_dir.glob("*.md")) + sorted(docs_dir.glob("*.txt"))


def chunk_document(path: Path, cfg: Config) -> list[tuple[str, str, Chunk]]:
    """(chunk_id, doc_id, chunk) for one document. The eval harness uses this too,
    so the chunk IDs it expects are exactly the ones stored here."""
    doc_id = path.stem
    tag = f"cs{cfg.chunking.chunk_size}-ov{cfg.chunking.chunk_overlap}"
    return [
        (f"{doc_id}#{tag}#{c.position}", doc_id, c)
        for c in chunk_text(path.read_text(), cfg.chunking.chunk_size, cfg.chunking.chunk_overlap)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    cfg = load_config(ap.parse_args().config)

    docs = list_docs(cfg)
    if not docs:
        raise SystemExit(f"No .md or .txt files found in {cfg.paths.docs_dir}")

    t0 = time.perf_counter()
    rows = [row for path in docs for row in chunk_document(path, cfg)]

    print(f"{len(docs)} documents -> {len(rows)} chunks. Embedding with {cfg.embedding.model} ...")
    vectors = embed_texts([c.text for _, _, c in rows], cfg.embedding.model)

    with connect() as conn:
        init_schema(conn)
        with conn.transaction():
            conn.execute("DELETE FROM chunks WHERE index_name = %s", (cfg.index_name,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (chunk_id, index_name, doc_id, position, start_char, end_char, text, embedding)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (cid, cfg.index_name, doc_id, c.position, c.start_char, c.end_char, c.text, vec)
                        for (cid, doc_id, c), vec in zip(rows, vectors)
                    ],
                )
    print(f"Stored {len(rows)} chunks in index '{cfg.index_name}' ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
