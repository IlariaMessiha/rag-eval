"""Read every document, chunk it, embed it, store it in pgvector.

Usage:  python -m app.ingest [--config configs/base.yaml]
Safe to re-run: it replaces the chunks for this config's index.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .chunking import chunk_text
from .config import ROOT, load_config
from .db import connect, init_schema
from .embed import embed_texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    cfg = load_config(ap.parse_args().config)

    docs = sorted((ROOT / cfg.paths.docs_dir).glob("*.md")) + sorted((ROOT / cfg.paths.docs_dir).glob("*.txt"))
    if not docs:
        raise SystemExit(f"No .md or .txt files found in {cfg.paths.docs_dir}")

    t0 = time.perf_counter()
    rows = []
    tag = f"cs{cfg.chunking.chunk_size}-ov{cfg.chunking.chunk_overlap}"
    for path in docs:
        doc_id = path.stem
        for c in chunk_text(path.read_text(), cfg.chunking.chunk_size, cfg.chunking.chunk_overlap):
            rows.append((f"{doc_id}#{tag}#{c.position}", doc_id, c))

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
