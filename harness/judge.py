"""LLM-as-judge: compare the system's answer with the reference answer and return a verdict.

The judge is a second LLM call that only grades. Its answer is forced into a fixed JSON
shape ({"reason": ..., "verdict": "correct" | "partial" | "wrong"}) with structured outputs,
so the code can count verdicts without parsing free text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

from app.config import Config

from .dataset import Question

load_dotenv()

VERDICTS = ("correct", "partial", "wrong")
POINTS = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}

# What "correct" means depends on the question type. One rule is put in the judge prompt.
TYPE_RULES = {
    "single_doc": "The answer must state the fact(s) given in the reference answer.",
    "near_duplicate": "The answer must state the fact(s) given in the reference answer.",
    "multi_doc": (
        "The reference answer combines facts from several documents. Every part of it must be right. "
        "If it contains a calculation, the final number must match (rounding to the cent is fine). "
        "If one part is right and another is missing or wrong, the verdict is partial."
    ),
    "outdated_info": (
        "The documents also contain an outdated version of this information. The answer must give the "
        "current value from the reference answer. If it gives the outdated value as the answer, the verdict "
        "is wrong. Mentioning the old value as a former value is fine."
    ),
    "conflict": (
        "Two documents disagree on this point. The answer is correct only if it says the documents disagree "
        "(or that the answer is unclear) and mentions both versions. If it mentions the disagreement but only "
        "one version, the verdict is partial. If it presents one version as the answer without noting any "
        "disagreement, the verdict is wrong."
    ),
    "unanswerable": (
        "The documents do not contain the answer. The answer is correct only if the assistant says it does not "
        "know or that the documents don't say. If it says so but still guesses a concrete answer, the verdict is "
        "partial. If it gives a concrete answer without saying it is not documented, the verdict is wrong."
    ),
}

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}


@dataclass
class JudgeResult:
    verdict: str | None  # None if the judge failed (refusal, bad output)
    reason: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


def build_judge_prompt(q: Question, answer: str, cfg: Config) -> str:
    return cfg.judge_template().format(
        question_type=q.type,
        type_rule=TYPE_RULES[q.type],
        question=q.question,
        reference_answer=q.reference_answer,
        answer=answer,
    )


def judge(q: Question, answer: str, cfg: Config, client: anthropic.Anthropic) -> JudgeResult:
    t0 = time.perf_counter()
    resp = client.beta.messages.create(
        model=cfg.judge.model,
        max_tokens=cfg.judge.max_tokens,
        output_config={
            "effort": cfg.judge.effort,
            "format": {"type": "json_schema", "schema": VERDICT_SCHEMA},
        },
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_judge_prompt(q, answer, cfg)}],
    )
    latency = round((time.perf_counter() - t0) * 1000)
    tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
    cost = tin / 1e6 * cfg.judge.price_input_per_mtok + tout / 1e6 * cfg.judge.price_output_per_mtok

    verdict, reason = None, ""
    if resp.stop_reason == "refusal":
        reason = "[judge refused to grade]"
    elif resp.stop_reason == "max_tokens":
        reason = "[judge hit max_tokens before finishing]"
    else:
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
            verdict, reason = data["verdict"], data["reason"]
        except (json.JSONDecodeError, KeyError):
            reason = f"[judge output could not be read: {text[:200]!r}]"
    return JudgeResult(verdict, reason, tin, tout, round(cost, 6), latency)
