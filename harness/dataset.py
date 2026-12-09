"""Step 2: the evaluation dataset. Load it, check it, and find which chunks hold each answer.

Usage:  python -m harness.dataset [--config configs/base.yaml]

The dataset stores evidence as exact quotes, not chunk IDs, because chunk IDs change with
the chunking settings. gold_chunks() turns the quotes into chunk IDs for a given config,
using the same chunking code as ingest, so it needs no database.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.config import ROOT, Config, load_config
from app.ingest import chunk_document, list_docs

DATASET = ROOT / "data/eval/questions.jsonl"
TYPES = ("single_doc", "multi_doc", "near_duplicate", "outdated_info", "conflict", "unanswerable")


@dataclass(frozen=True)
class Evidence:
    doc: str    # document ID: file name without extension
    quote: str  # exact text, found exactly once in that document


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    reference_answer: str
    source_docs: tuple[str, ...]
    evidence: tuple[Evidence, ...]

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_dataset(path: Path = DATASET) -> list[Question]:
    questions = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            questions.append(Question(
                id=d["id"],
                type=d["type"],
                question=d["question"],
                reference_answer=d["reference_answer"],
                source_docs=tuple(d["source_docs"]),
                evidence=tuple(Evidence(e["doc"], e["quote"]) for e in d["evidence"]),
            ))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path.name} line {n}: {exc!r}") from exc
    return questions


def validate(questions: list[Question], cfg: Config) -> list[str]:
    """Return a list of problems; empty means the dataset is consistent with the documents."""
    docs = {p.stem: p.read_text() for p in list_docs(cfg)}
    errors = []
    for qid, count in Counter(q.id for q in questions).items():
        if count > 1:
            errors.append(f"{qid}: id used {count} times")
    for q in questions:
        if q.type not in TYPES:
            errors.append(f"{q.id}: unknown type '{q.type}'")
        if not q.question.strip() or not q.reference_answer.strip():
            errors.append(f"{q.id}: empty question or reference_answer")
        if q.answerable and not q.evidence:
            errors.append(f"{q.id}: needs at least one evidence quote")
        if not q.answerable and q.evidence:
            errors.append(f"{q.id}: unanswerable questions must have no evidence")
        if set(q.source_docs) != {e.doc for e in q.evidence}:
            errors.append(f"{q.id}: source_docs does not match the documents in evidence")
        for e in q.evidence:
            if e.doc not in docs:
                errors.append(f"{q.id}: document '{e.doc}' not found in {cfg.paths.docs_dir}")
                continue
            found = docs[e.doc].count(e.quote)
            if found != 1:
                errors.append(f"{q.id}: quote found {found} times in '{e.doc}' (must be exactly 1): {e.quote!r}")
    return errors


def gold_chunks(questions: list[Question], cfg: Config) -> dict[str, list[list[str]]]:
    """For each question, one list of chunk IDs per evidence quote."""
    return {qid: [ids for ids, _ in ev] for qid, ev in _locate_evidence(questions, cfg).items()}


def _locate_evidence(questions: list[Question], cfg: Config) -> dict[str, list[tuple[list[str], bool]]]:
    """For each question and evidence quote: (gold chunk IDs, whether a chunk border cuts the quote).

    A chunk is gold for a quote if it contains the whole quote. When a quote is cut by
    a chunk border (small chunk sizes), every chunk that overlaps it counts instead.
    Retrieval found a piece of evidence if it returned at least one of its chunks.
    """
    by_doc = {p.stem: (p.read_text(), chunk_document(p, cfg)) for p in list_docs(cfg)}
    located = {}
    for q in questions:
        per_evidence = []
        for e in q.evidence:
            text, chunks = by_doc[e.doc]
            start = text.index(e.quote)
            end = start + len(e.quote)
            whole = [cid for cid, _, c in chunks if c.start_char <= start and end <= c.end_char]
            overlap = [cid for cid, _, c in chunks if c.start_char < end and start < c.end_char]
            per_evidence.append((whole or overlap, not whole))
        located[q.id] = per_evidence
    return located


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--dataset", default=str(DATASET))
    args = ap.parse_args()
    cfg = load_config(args.config)

    questions = load_dataset(Path(args.dataset))
    errors = validate(questions, cfg)
    if errors:
        print(f"{len(errors)} problem(s) in the dataset:")
        print("\n".join(f"  {e}" for e in errors))
        raise SystemExit(1)

    print(f"{len(questions)} questions, all evidence found in the documents.\n")
    print("By type:")
    for t, n in Counter(q.type for q in questions).most_common():
        print(f"  {t:<15} {n}")

    docs = list_docs(cfg)
    n_chunks = sum(len(chunk_document(p, cfg)) for p in docs)
    split = [qid for qid, ev in _locate_evidence(questions, cfg).items() if any(cut for _, cut in ev)]
    unused = sorted({p.stem for p in docs} - {d for q in questions for d in q.source_docs})
    print(f"\nWith config '{cfg.name}' ({cfg.index_name}):")
    print(f"  {len(docs)} documents, {n_chunks} chunks; top_k={cfg.retrieval.top_k} retrieves "
          f"{cfg.retrieval.top_k / n_chunks:.0%} of the corpus per question")
    print(f"  evidence cut by a chunk border: {', '.join(split) or 'none'}")
    print(f"  documents no question points to (distractors): {', '.join(unused) or 'none'}")


if __name__ == "__main__":
    main()
