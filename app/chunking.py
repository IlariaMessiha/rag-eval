"""Split a document into overlapping windows of N tokens."""
from __future__ import annotations

from dataclasses import dataclass

import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    position: int
    start_char: int
    end_char: int
    text: str


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    tokens = _enc.encode(text)
    # character offset where each token starts, so chunks can be traced back to the source
    offsets, pos = [], 0
    for t in tokens:
        offsets.append(pos)
        pos += len(_enc.decode([t]))
    offsets.append(pos)

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for i, start in enumerate(range(0, len(tokens), step)):
        end = min(start + chunk_size, len(tokens))
        s, e = offsets[start], offsets[end]
        chunks.append(Chunk(position=i, start_char=s, end_char=e, text=text[s:e]))
        if end == len(tokens):
            break
    return chunks
