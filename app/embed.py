"""Turn text into vectors with a small local model (downloaded once, then cached)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding


@lru_cache(maxsize=4)
def _model(name: str) -> TextEmbedding:
    return TextEmbedding(model_name=name)


def embed_texts(texts: list[str], model: str) -> list[np.ndarray]:
    return list(_model(model).embed(texts))


def embed_query(text: str, model: str) -> np.ndarray:
    # bge models work best when queries (not documents) get this prefix
    if "bge" in model.lower():
        text = "Represent this sentence for searching relevant passages: " + text
    return embed_texts([text], model)[0]
