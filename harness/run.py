"""Run the whole evaluation: ask every question, score retrieval, have the judge grade each answer.

Usage:  python -m harness.run [--config configs/base.yaml] [--ids q001,q030] [--limit 5] [--workers 4]

Writes runs/<timestamp>_<config name>/results.jsonl (one line per question) and summary.json,
then prints a report by question type.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import anthropic

from app.config import ROOT, Config, load_config
from app.embed import embed_query
from app.rag import answer

from .dataset import DATASET, TYPES, Question, gold_chunks, load_dataset, validate
from .judge import POINTS, judge


def retrieval_recall(retrieved: list[str], gold: list[list[str]]) -> float | None:
    """Share of evidence quotes for which at least one gold chunk was retrieved.
    None for unanswerable questions, which have no evidence."""
    if not gold:
        return None
    hit = set(retrieved)
    return sum(any(cid in hit for cid in ids) for ids in gold) / len(gold)


def evaluate_one(q: Question, gold: list[list[str]], cfg: Config, client: anthropic.Anthropic) -> dict:
    row = {"id": q.id, "type": q.type, "question": q.question, "reference_answer": q.reference_answer}
    try:
        r = answer(q.question, cfg)
    except Exception as exc:  # keep going: one failed question must not stop the run
        return {**row, "error": f"rag: {exc!r}"}
    retrieved = [c.chunk_id for c in r.chunks]
    row.update(
        answer=r.answer,
        stop_reason=r.stop_reason,
        retrieved=[{"chunk_id": c.chunk_id, "score": round(c.score, 4)} for c in r.chunks],
        gold_chunks=gold,
        recall=retrieval_recall(retrieved, gold),
        rag={"input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
             "cost_usd": r.cost_usd, "latency_ms": r.latency_ms},
    )
    try:
        j = judge(q, r.answer, cfg, client)
    except Exception as exc:
        return {**row, "error": f"judge: {exc!r}"}
    row.update(
        verdict=j.verdict,
        judge_reason=j.reason,
        judge={"input_tokens": j.input_tokens, "output_tokens": j.output_tokens,
               "cost_usd": j.cost_usd, "latency_ms": j.latency_ms},
    )
    return row


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)

    def stats(group: list[dict]) -> dict:
        graded = [r for r in group if r.get("verdict")]
        recalls = [r["recall"] for r in group if r.get("recall") is not None]
        return {
            "n": len(group),
            "recall": _mean(recalls),
            "correct": sum(r["verdict"] == "correct" for r in graded),
            "partial": sum(r["verdict"] == "partial" for r in graded),
            "wrong": sum(r["verdict"] == "wrong" for r in graded),
            "score": _mean([POINTS[r["verdict"]] for r in graded]),
            "errors": sum(1 for r in group if "error" in r or not r.get("verdict")),
        }

    # Where did answerable questions fail? "found" = retrieval returned all the evidence.
    diagnosis = {"found_and_correct": 0, "found_but_not_correct": 0,
                 "missed_but_correct": 0, "missed_and_not_correct": 0}
    for r in rows:
        if r.get("recall") is None or not r.get("verdict"):
            continue
        found = "found" if r["recall"] == 1.0 else "missed"
        ok = r["verdict"] == "correct"
        key = {("found", True): "found_and_correct", ("found", False): "found_but_not_correct",
               ("missed", True): "missed_but_correct", ("missed", False): "missed_and_not_correct"}[(found, ok)]
        diagnosis[key] += 1

    cost = sum(r.get("rag", {}).get("cost_usd", 0) + r.get("judge", {}).get("cost_usd", 0) for r in rows)
    return {
        "overall": stats(rows),
        "by_type": {t: stats(by_type[t]) for t in TYPES if t in by_type},
        "diagnosis": diagnosis,
        "rag_cost_usd": round(sum(r.get("rag", {}).get("cost_usd", 0) for r in rows), 4),
        "total_cost_usd": round(cost, 4),
        "mean_rag_latency_ms": _mean([r["rag"]["latency_ms"]["total"] for r in rows if "rag" in r]),
    }


def print_report(s: dict, run_dir: Path) -> None:
    def pct(x):
        return "  -  " if x is None else f"{x:5.0%}"
    print(f"\n{'type':<15} {'n':>3}  {'recall':>6}  {'correct':>7} {'partial':>7} {'wrong':>5}  {'score':>5}")
    for name, st in [*s["by_type"].items(), ("ALL", s["overall"])]:
        if name == "ALL":
            print("-" * 60)
        print(f"{name:<15} {st['n']:>3}  {pct(st['recall']):>6}  {st['correct']:>7} {st['partial']:>7} "
              f"{st['wrong']:>5}  {pct(st['score']):>5}")
    d = s["diagnosis"]
    print("\nAnswerable questions, retrieval vs answer:")
    print(f"  all evidence retrieved, answer correct      {d['found_and_correct']:>3}")
    print(f"  all evidence retrieved, answer NOT correct  {d['found_but_not_correct']:>3}   <- generation problem (prompt / model)")
    print(f"  evidence missed,        answer NOT correct  {d['missed_and_not_correct']:>3}   <- retrieval problem (chunking / top_k)")
    print(f"  evidence missed,        answer correct      {d['missed_but_correct']:>3}   <- check these: lucky, or evidence in another chunk")
    if s["overall"]["errors"]:
        print(f"\n{s['overall']['errors']} question(s) not graded (errors): see results.jsonl")
    print(f"\ncost: ${s['total_cost_usd']:.4f} (RAG ${s['rag_cost_usd']:.4f}, rest is the judge)   "
          f"mean RAG latency: {s['mean_rag_latency_ms']:.0f} ms")
    print(f"results: {run_dir.relative_to(ROOT)}/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--ids", help="comma-separated question IDs, e.g. q001,q030")
    ap.add_argument("--limit", type=int, help="only the first N questions (for a quick, cheap test)")
    ap.add_argument("--workers", type=int, default=4, help="questions processed in parallel")
    args = ap.parse_args()
    cfg = load_config(args.config)

    questions = load_dataset(Path(args.dataset))
    errors = validate(questions, cfg)
    if errors:
        raise SystemExit("The dataset has problems, run `make dataset` to see them.")
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("No questions selected.")

    gold = gold_chunks(questions, cfg)
    client = anthropic.Anthropic()
    embed_query("warm-up", cfg.embedding.model)  # load the embedding model once, before the threads start

    started = datetime.now(timezone.utc)
    run_dir = ROOT / "runs" / f"{started:%Y%m%d-%H%M%S}_{cfg.name}"
    run_dir.mkdir(parents=True)
    print(f"Evaluating {len(questions)} questions with config '{cfg.name}' -> {run_dir.relative_to(ROOT)}/")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (run_dir / "results.jsonl").open("w") as f:
        futures = [pool.submit(evaluate_one, q, gold[q.id], cfg, client) for q in questions]
        for i, fut in enumerate(futures, 1):
            row = fut.result()
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            status = row.get("error") or row.get("verdict") or "not graded"
            print(f"  [{i:>2}/{len(questions)}] {row['id']} {row['type']:<15} {status}")

    summary = {
        "started": started.isoformat(),
        "config_name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "judge_fingerprint": cfg.judge_fingerprint(),
        "index_name": cfg.index_name,
        "prompt_version": cfg.prompt.version,
        "judge_model": cfg.judge.model,
        "dataset": str(Path(args.dataset).resolve().relative_to(ROOT)) if Path(args.dataset).resolve().is_relative_to(ROOT) else args.dataset,
        "question_ids": [q.id for q in questions],
        **summarize(rows),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print_report(summary, run_dir)


if __name__ == "__main__":
    main()
