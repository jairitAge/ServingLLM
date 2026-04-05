#!/usr/bin/env python3
"""
Build a 100-session × 3-turn multi-turn dataset and emit simulator JSONL
compatible with sharegpt_req*_llama.jsonl (input/output token ids + Poisson arrivals).

Sessions are independent topics; each session has three human/gpt pairs, and later
turns include prior user+assistant text in the prompt, matching augmented_sharegpt_to_jsonl.py.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from augmented_sharegpt_to_jsonl import load_tokenizer


def topic_label(session_idx: int) -> str:
    prefixes = ["Intro to", "Basics of", "Applied", "Theory of", "Practical notes on"]
    subjects = [
        "Python asyncio",
        "REST API design",
        "HTTP caching",
        "TCP congestion control",
        "linear algebra",
        "probability",
        "statistics",
        "information theory",
        "operating systems",
        "virtual memory",
        "database indexing",
        "SQL query planning",
        "distributed consensus",
        "vector clocks",
        "GPU kernels",
        "memory bandwidth",
        "compiler optimizations",
        "regular expressions",
        "graph algorithms",
        "dynamic programming",
        "numerical stability",
        "floating point",
        "cryptographic hashing",
        "TLS handshakes",
        "container networking",
        "Kubernetes scheduling",
        "observability metrics",
        "log aggregation",
        "tracing spans",
        "load testing",
        "queueing theory",
        "Poisson processes",
        "sampling bias",
        "experiment design",
        "A/B testing pitfalls",
        "causal inference",
        "gradient descent",
        "backpropagation",
        "transformer attention",
        "tokenization tradeoffs",
        "RAG retrieval",
        "embedding drift",
        "evaluation metrics",
        "hallucination mitigation",
        "prompt injection defenses",
        "structured outputs",
        "tool calling patterns",
        "multi-agent coordination",
        "state machines",
        "property-based testing",
        "fuzzing strategies",
        "static analysis",
        "dependency management",
        "semantic versioning",
        "API backwards compatibility",
        "error budgets",
        "SLOs and SLIs",
        "incident response",
        "postmortems",
        "capacity planning",
        "cost modeling",
        "energy efficiency",
        "NLP preprocessing",
        "speech features",
        "computer vision pipelines",
        "data labeling",
        "active learning",
        "model compression",
        "quantization",
        "speculative decoding",
        "KV-cache paging",
        "prefix caching",
        "batching strategies",
        "scheduling fairness",
        "multi-tenant isolation",
        "rate limiting",
        "backpressure",
        "idempotency keys",
        "exactly-once semantics",
        "stream processing",
        "windowed aggregations",
        "CDC patterns",
        "schema evolution",
        "data contracts",
        "lakehouse tradeoffs",
        "columnar storage",
        "join algorithms",
        "index selectivity",
        "transaction isolation",
        "deadlock avoidance",
        "leader election",
        "gossip protocols",
        "CRDTs",
        "conflict resolution",
        "event sourcing",
        "CQRS",
        "domain modeling",
        "testing pyramid",
        "contract tests",
        "feature flags",
        "canary releases",
        "blue/green deploys",
        "rollbacks",
        "config management",
        "secrets rotation",
        "least privilege",
        "threat modeling",
        "STRIDE",
        "OWASP basics",
        "SSRF defenses",
        "XSS sanitization",
        "CSRF tokens",
        "content security policy",
        "supply chain security",
        "SBOM concepts",
        "reproducible builds",
        "deterministic tests",
        "flaky test triage",
        "benchmark harnesses",
        "profiling hotspots",
        "allocators",
        "page faults",
        "NUMA awareness",
        "SIMD basics",
        "cache locality",
        "branch prediction",
        "lock-free structures",
        "atomics and memory order",
    ]
    p = prefixes[session_idx % len(prefixes)]
    s = subjects[session_idx % len(subjects)]
    track = session_idx // len(subjects) + 1
    return f"{p} {s} (session {session_idx + 1}, track {track})"


def build_sharegpt_rows(num_sessions: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(num_sessions):
        topic = topic_label(i)

        h1 = (
            f"I am studying “{topic}” as an independent topic. "
            "What is the single most important definition or mental model I should lock in first, "
            "and why does it matter?"
        )
        a1 = (
            f"For “{topic}”, start by anchoring the core object of study: what is being optimized, "
            "measured, or preserved, and what are the main failure modes. "
            "That framing matters because it tells you what to validate in examples and what to "
            "monitor when you change assumptions."
        )

        h2 = (
            "Give one concrete, small example (like a toy scenario or a minimal workflow) that "
            f"illustrates that mental model for this topic, with clear inputs and outputs."
        )
        a2 = (
            "Imagine a tiny end-to-end slice: you pick one representative input, walk it through "
            "two or three explicit steps, and state what becomes true at each step. "
            "Keep the example small so you can see where invariants hold and where they can break."
        )

        h3 = (
            "What is one common mistake beginners make here, and what simple habit prevents it "
            "when working on this topic in practice?"
        )
        a3 = (
            "A common mistake is optimizing or generalizing before you have a tight baseline and "
            "clear success criteria. "
            "A simple habit is to write down assumptions, then add a quick check (test, metric, "
            "or trace) that would fail early if an assumption is wrong."
        )

        rows.append(
            {
                "id": f"manual_independent_{i:04d}",
                "topic": topic,
                "conversations": [
                    {"from": "human", "value": h1},
                    {"from": "gpt", "value": a1},
                    {"from": "human", "value": h2},
                    {"from": "gpt", "value": a2},
                    {"from": "human", "value": h3},
                    {"from": "gpt", "value": a3},
                ],
            }
        )

    return rows


def sessions_from_sharegpt_rows(rows: List[Dict[str, Any]]) -> List[List[Tuple[str, str]]]:
    """Mirror dataset/augmented_sharegpt_to_jsonl.load_sessions without reading a file."""
    sessions: List[List[Tuple[str, str]]] = []
    for row in rows:
        conversations = row.get("conversations", [])
        context = ""
        turns: List[Tuple[str, str]] = []

        for j in range(0, len(conversations) - 1, 2):
            human = conversations[j]
            gpt = conversations[j + 1]
            if human.get("from") != "human" or gpt.get("from") != "gpt":
                continue

            prompt = str(human.get("value", "")).strip()
            response = str(gpt.get("value", "")).strip()
            if not prompt or not response:
                continue

            if context:
                input_text = context.strip() + "\n\n" + prompt
            else:
                input_text = prompt

            turns.append((input_text, response))

            current_turn = prompt + "\n" + response
            if context:
                context += "\n\n" + current_turn
            else:
                context = current_turn

        if turns:
            sessions.append(turns)

    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description="Build manual 100×3 multi-turn Llama JSONL trace.")
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path(__file__).resolve().parent / "sharegpt_manual100x3_req300_rate10_llama.jsonl",
    )
    parser.add_argument(
        "--output-sharegpt-json",
        type=Path,
        default=Path(__file__).resolve().parent / "manual_100x3_independent_topics_sharegpt.json",
    )
    parser.add_argument(
        "--tokenizer-name",
        type=str,
        default="meta-llama/Llama-3.1-8B",
        help="Same default as augmented_sharegpt_to_jsonl.py",
    )
    parser.add_argument("--request-per-sec", type=float, default=10.0)
    parser.add_argument("--first-arrival-time", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-length", type=int, default=2048)
    parser.add_argument("--max-output-length", type=int, default=2048)
    parser.add_argument("--max-kv-length", type=int, default=2048)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = build_sharegpt_rows(100)
    args.output_sharegpt_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_sharegpt_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    sessions = sessions_from_sharegpt_rows(rows)
    assert len(sessions) == 100
    assert all(len(t) == 3 for t in sessions)

    tokenizer = load_tokenizer(args.tokenizer_name)

    time_offset_ns = int(args.first_arrival_time * 1_000_000_000)
    request_count = 0
    truncated = 0

    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for sid in range(len(sessions)):
            for turn_idx in range(3):
                input_text, output_text = sessions[sid][turn_idx]

                input_tokens = tokenizer(input_text, add_special_tokens=False)["input_ids"]
                output_tokens = tokenizer(output_text, add_special_tokens=False)["input_ids"]

                original_input_len = len(input_tokens)
                original_output_len = len(output_tokens)

                if len(output_tokens) > args.max_output_length:
                    output_tokens = output_tokens[: args.max_output_length]
                input_limit = min(
                    args.max_input_length,
                    max(args.max_kv_length - len(output_tokens), 1),
                )
                if len(input_tokens) > input_limit:
                    input_tokens = input_tokens[-input_limit:]

                if len(input_tokens) != original_input_len or len(output_tokens) != original_output_len:
                    truncated += 1

                interval_ns = int(np.random.exponential(scale=1e9 / args.request_per_sec))
                time_offset_ns += interval_ns

                record = {
                    "input_toks": len(input_tokens),
                    "output_toks": len(output_tokens),
                    "arrival_time_ns": time_offset_ns,
                    "input_tok_ids": input_tokens,
                    "output_tok_ids": output_tokens,
                    "session_id": sid,
                    "turn_in_session": turn_idx,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                request_count += 1

    print(f"Wrote ShareGPT source: {args.output_sharegpt_json} ({len(rows)} sessions)")
    print(f"Wrote JSONL requests: {args.output_jsonl} ({request_count} lines)")
    print(f"Truncated turns: {truncated}")


if __name__ == "__main__":
    main()
