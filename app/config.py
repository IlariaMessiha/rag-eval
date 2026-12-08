"""Load a YAML config file into plain Python objects."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Chunking:
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class Embedding:
    model: str


@dataclass(frozen=True)
class Retrieval:
    top_k: int


@dataclass(frozen=True)
class LLM:
    provider: str
    model: str
    effort: str
    max_tokens: int
    refusal_fallback: bool
    price_input_per_mtok: float
    price_output_per_mtok: float


@dataclass(frozen=True)
class Prompt:
    version: str


@dataclass(frozen=True)
class Paths:
    docs_dir: str
    run_log: str


@dataclass(frozen=True)
class Config:
    name: str
    chunking: Chunking
    embedding: Embedding
    retrieval: Retrieval
    llm: LLM
    prompt: Prompt
    paths: Paths

    @property
    def index_name(self) -> str:
        """Chunks depend on chunking + embedding settings only.
        Two configs that share these reuse the same stored chunks."""
        return f"{self.embedding.model}|cs{self.chunking.chunk_size}|ov{self.chunking.chunk_overlap}"

    def fingerprint(self) -> str:
        """Short hash of the full config, written into every log line."""
        raw = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:10]

    def prompt_template(self) -> str:
        return (ROOT / "prompts" / f"{self.prompt.version}.txt").read_text()


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    d = yaml.safe_load(p.read_text())
    return Config(
        name=d["name"],
        chunking=Chunking(**d["chunking"]),
        embedding=Embedding(**d["embedding"]),
        retrieval=Retrieval(**d["retrieval"]),
        llm=LLM(**d["llm"]),
        prompt=Prompt(**d["prompt"]),
        paths=Paths(**d["paths"]),
    )
