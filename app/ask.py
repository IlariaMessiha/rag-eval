"""Ask one question from the command line. Every run is appended to runs/ask_log.jsonl.

Usage:  python -m app.ask "How long is the battery warranty?" [--config configs/base.yaml] [--json]
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone

from .config import ROOT, load_config
from .rag import answer


def log_run(result: dict, cfg) -> str:
    run_id = uuid.uuid4().hex[:12]
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_name": cfg.name,
        "config_fingerprint": cfg.fingerprint(),
        "index_name": cfg.index_name,
        "prompt_version": cfg.prompt.version,
        **result,
    }
    path = ROOT / cfg.paths.run_log
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return run_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    cfg = load_config(args.config)
    result = answer(args.question, cfg).to_dict()
    run_id = log_run(result, cfg)

    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"\n{result['answer']}\n")
    print("Sources:")
    for c in result["chunks"]:
        print(f"  {c['score']:.3f}  {c['chunk_id']}")
    lat = result["latency_ms"]
    print(
        f"\ntokens in/out: {result['input_tokens']}/{result['output_tokens']}  "
        f"cost: ${result['cost_usd']:.4f}  latency: {lat['total']} ms "
        f"(retrieval {lat['retrieval']}, generation {lat['generation']})"
    )
    print(f"logged as run {run_id} -> {cfg.paths.run_log}")


if __name__ == "__main__":
    main()
