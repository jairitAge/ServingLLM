import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class FallbackTokenizer:
    """Deterministic local tokenizer when transformers is unavailable."""

    def __init__(self, vocab_size: int = 32000):
        self.vocab_size = vocab_size

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, List[int]]:
        pieces = TOKEN_RE.findall(text)
        input_ids = [self._stable_token_id(piece) for piece in pieces]
        return {"input_ids": input_ids}

    def _stable_token_id(self, token: str) -> int:
        digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % self.vocab_size


def load_tokenizer(tokenizer_name: str):
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ModuleNotFoundError:
        print(
            "[warning] transformers is not installed. "
            "Falling back to a deterministic local tokenizer."
        )
        return FallbackTokenizer()

    try:
        return AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    except Exception as exc:
        print(
            f"[warning] failed to load tokenizer '{tokenizer_name}': {exc}\n"
            "Falling back to a deterministic local tokenizer."
        )
        return FallbackTokenizer()


def load_sessions(path: Path) -> List[List[Tuple[str, str]]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    sessions: List[List[Tuple[str, str]]] = []
    for row in data:
        conversations = row.get("conversations", [])
        context = ""
        turns: List[Tuple[str, str]] = []

        for i in range(0, len(conversations) - 1, 2):
            human = conversations[i]
            gpt = conversations[i + 1]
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
    parser = argparse.ArgumentParser(
        description="Convert local ShareGPT-style multi-turn data into simulator JSONL request flow."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "sharegpt_multi_turn_augmented_300.json",
        help="ShareGPT-style JSON file produced by build_augmented_sharegpt.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "sharegpt_multi_turn_augmented_req300_rate10.jsonl",
        help="Output JSONL request file for the simulator.",
    )
    parser.add_argument(
        "--tokenizer-name",
        type=str,
        default="meta-llama/Llama-3.1-8B",
        help="HuggingFace tokenizer name. Falls back to a local tokenizer if unavailable.",
    )
    parser.add_argument(
        "--request-per-sec",
        type=float,
        default=10,
        help="Poisson arrival rate in requests per second.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=300,
        help="Maximum number of requests to emit.",
    )
    parser.add_argument(
        "--max-input-length",
        type=int,
        default=2048,
        help="Maximum allowed prompt token length.",
    )
    parser.add_argument(
        "--max-output-length",
        type=int,
        default=2048,
        help="Maximum allowed output token length.",
    )
    parser.add_argument(
        "--max-kv-length",
        type=int,
        default=2048,
        help="Maximum allowed prompt+output token length.",
    )
    parser.add_argument(
        "--first-arrival-time",
        type=float,
        default=0.0,
        help="First arrival time in seconds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        default=True,
        help="Truncate overlength samples instead of skipping them.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    tokenizer = load_tokenizer(args.tokenizer_name)
    sessions = load_sessions(args.input)
    session_indices = [0] * len(sessions)

    request_count = 0
    skipped = 0
    truncated = 0
    time_offset_ns = int(args.first_arrival_time * 1_000_000_000)

    with args.output.open("w", encoding="utf-8") as fout:
        while request_count < args.max_requests:
            available_sessions = [
                i for i, idx in enumerate(session_indices) if idx < len(sessions[i])
            ]
            if not available_sessions:
                break

            sid = random.choice(available_sessions)
            input_text, output_text = sessions[sid][session_indices[sid]]
            session_indices[sid] += 1

            input_tokens = tokenizer(input_text, add_special_tokens=False)["input_ids"]
            output_tokens = tokenizer(output_text, add_special_tokens=False)["input_ids"]

            original_input_len = len(input_tokens)
            original_output_len = len(output_tokens)

            if args.truncate:
                if len(output_tokens) > args.max_output_length:
                    output_tokens = output_tokens[: args.max_output_length]
                input_limit = min(
                    args.max_input_length,
                    max(args.max_kv_length - len(output_tokens), 1),
                )
                if len(input_tokens) > input_limit:
                    input_tokens = input_tokens[-input_limit:]

                if (
                    len(input_tokens) != original_input_len
                    or len(output_tokens) != original_output_len
                ):
                    truncated += 1
            elif (
                len(input_tokens) > args.max_input_length
                or len(output_tokens) > args.max_output_length
                or len(input_tokens) + len(output_tokens) > args.max_kv_length
            ):
                skipped += 1
                continue

            interval_ns = int(np.random.exponential(scale=1e9 / args.request_per_sec))
            time_offset_ns += interval_ns

            record = {
                "input_toks": len(input_tokens),
                "output_toks": len(output_tokens),
                "arrival_time_ns": time_offset_ns,
                "input_tok_ids": input_tokens,
                "output_tok_ids": output_tokens,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            request_count += 1

    print(f"Loaded {len(sessions)} sessions from {args.input}")
    print(f"Wrote {request_count} requests to {args.output}")
    print(f"Truncated {truncated} overlength turns")
    print(f"Skipped {skipped} overlength turns")


if __name__ == "__main__":
    main()
