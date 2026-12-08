"""The system under test: answer(question, config) -> AnswerResult."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import anthropic
from dotenv import load_dotenv

from .config import Config
from .db import connect
from .embed import embed_query

load_dotenv()  # reads ANTHROPIC_API_KEY from a .env file if present


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    score: float  # cosine similarity, 1.0 = identical
    text: str


@dataclass
class AnswerResult:
    question: str
    answer: str
    chunks: list[RetrievedChunk]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: dict = field(default_factory=dict)  # retrieval, generation, total
    stop_reason: str | None = None
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def retrieve(question: str, cfg: Config) -> list[RetrievedChunk]:
    qvec = embed_query(question, cfg.embedding.model)
    with connect() as conn:
        rows = conn.execute(
            """SELECT chunk_id, doc_id, text, 1 - (embedding <=> %s) AS score
               FROM chunks WHERE index_name = %s
               ORDER BY embedding <=> %s LIMIT %s""",
            (qvec, cfg.index_name, qvec, cfg.retrieval.top_k),
        ).fetchall()
    if not rows:
        raise RuntimeError(f"No chunks for index '{cfg.index_name}'. Run: python -m app.ingest --config <your config>")
    return [RetrievedChunk(chunk_id=r[0], doc_id=r[1], text=r[2], score=float(r[3])) for r in rows]


def build_prompt(question: str, chunks: list[RetrievedChunk], cfg: Config) -> str:
    sources = "\n\n".join(f'<source id="{c.chunk_id}">\n{c.text}\n</source>' for c in chunks)
    return cfg.prompt_template().format(sources=sources, question=question)


def generate(prompt: str, cfg: Config) -> tuple[str, int, int, str | None]:
    if cfg.llm.provider != "anthropic":
        raise NotImplementedError(f"Provider '{cfg.llm.provider}' is not wired up yet (planned for step 6)")
    import os
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and paste your key in it.")
    client = anthropic.Anthropic()
    kwargs = dict(
        model=cfg.llm.model,
        max_tokens=cfg.llm.max_tokens,
        output_config={"effort": cfg.llm.effort},
        messages=[{"role": "user", "content": prompt}],
    )
    if cfg.llm.refusal_fallback:
        kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    resp = client.beta.messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if resp.stop_reason == "refusal":
        text = text or "[model refused to answer]"
    return text, resp.usage.input_tokens, resp.usage.output_tokens, resp.stop_reason


def answer(question: str, cfg: Config) -> AnswerResult:
    t0 = time.perf_counter()
    chunks = retrieve(question, cfg)
    t1 = time.perf_counter()
    text, tin, tout, stop = generate(build_prompt(question, chunks, cfg), cfg)
    t2 = time.perf_counter()
    cost = tin / 1e6 * cfg.llm.price_input_per_mtok + tout / 1e6 * cfg.llm.price_output_per_mtok
    return AnswerResult(
        question=question,
        answer=text,
        chunks=chunks,
        input_tokens=tin,
        output_tokens=tout,
        cost_usd=round(cost, 6),
        latency_ms={
            "retrieval": round((t1 - t0) * 1000),
            "generation": round((t2 - t1) * 1000),
            "total": round((t2 - t0) * 1000),
        },
        stop_reason=stop,
        model=cfg.llm.model,
    )
