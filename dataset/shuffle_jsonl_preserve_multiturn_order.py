#!/usr/bin/env python3
"""
Shuffle JSONL request lines while preserving per-user (session) turn order.

Input is assumed to be grouped as: session0 = lines [0:3], session1 = [3:6], ...
Each session has K turns that must appear as turn0 before turn1 before ... in the output.

Uses random interleaving: repeatedly pick a random session among those with remaining turns,
emit its next turn. Recomputes arrival_time_ns with Poisson gaps (same as augmented builders).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunk_sessions(rows: List[Dict[str, Any]], turns_per_session: int) -> List[List[Dict[str, Any]]]:
    if rows and "session_id" in rows[0]:
        by_s: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_s[int(r["session_id"])].append(r)
        sessions: List[List[Dict[str, Any]]] = []
        for sid in sorted(by_s.keys()):
            turns = sorted(by_s[sid], key=lambda x: int(x.get("turn_in_session", 0)))
            sessions.append(turns)
        return sessions
    if len(rows) % turns_per_session != 0:
        raise ValueError(
            f"Line count {len(rows)} is not divisible by turns_per_session={turns_per_session}"
        )
    sessions = []
    for i in range(0, len(rows), turns_per_session):
        sessions.append(rows[i : i + turns_per_session])
    return sessions


def interleave_sessions(
    sessions: List[List[Dict[str, Any]]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Random merge of per-session sequences while keeping internal order."""
    n = len(sessions)
    idx = [0] * n
    out: List[Dict[str, Any]] = []

    while len(out) < sum(len(s) for s in sessions):
        available = [j for j in range(n) if idx[j] < len(sessions[j])]
        j = rng.choice(available)
        out.append(sessions[j][idx[j]])
        idx[j] += 1

    return out


def reassign_arrivals(
    rows: List[Dict[str, Any]],
    request_per_sec: float,
    first_arrival_time_s: float,
    seed: int,
) -> None:
    """Match augmented_sharegpt_to_jsonl / build_manual: each request advances time by Exp(rate)."""
    np.random.seed(seed)
    time_offset_ns = int(first_arrival_time_s * 1_000_000_000)
    for rec in rows:
        interval_ns = int(np.random.exponential(scale=1e9 / request_per_sec))
        time_offset_ns += interval_ns
        rec["arrival_time_ns"] = time_offset_ns


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffle JSONL while preserving multi-turn order per user.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "sharegpt_manual100x3_req300_rate10_llama.jsonl",
    )
    parser.add_argument("--output", type=Path, default=None, help="Default: overwrite --input")
    parser.add_argument("--turns-per-session", type=int, default=3)
    parser.add_argument("--request-per-sec", type=float, default=10.0)
    parser.add_argument("--first-arrival-time", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = args.output or args.input

    rows = load_jsonl(args.input)
    sessions = chunk_sessions(rows, args.turns_per_session)

    rng = random.Random(args.seed)
    shuffled = interleave_sessions(sessions, rng)

    reassign_arrivals(shuffled, args.request_per_sec, args.first_arrival_time, args.seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for rec in shuffled:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Sessions: {len(sessions)} × {args.turns_per_session} turns")
    print(f"Wrote {len(shuffled)} lines to {out_path}")


if __name__ == "__main__":
    main()
