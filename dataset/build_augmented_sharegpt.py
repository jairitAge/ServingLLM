import argparse
import json
import random
from pathlib import Path
from typing import Iterable, List, Dict, Any


DEFAULT_INPUTS = [
    "wikimqa_s_augmented.json",
    "musique_s_augmented.json",
    "samsum_augmented.json",
]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_answer(value: Any) -> str:
    if isinstance(value, list):
        for item in value:
            normalized = normalize_answer(item)
            if normalized:
                return normalized
        return ""
    if value is None:
        return ""
    return str(value).strip()


def normalize_context(item: Dict[str, Any]) -> str:
    context = item.get("context")
    if isinstance(context, str) and context.strip():
        return context.strip()

    ctxs = item.get("ctxs")
    if isinstance(ctxs, list):
        blocks = []
        for idx, ctx in enumerate(ctxs, start=1):
            if not isinstance(ctx, dict):
                continue
            title = str(ctx.get("title", "")).strip()
            text = str(ctx.get("text", "")).strip()
            if not text:
                continue
            if title:
                blocks.append(f"[Document {idx}] {title}\n{text}")
            else:
                blocks.append(f"[Document {idx}]\n{text}")
        if blocks:
            return "\n\n".join(blocks)

    input_text = item.get("input")
    if isinstance(input_text, str) and input_text.strip():
        return input_text.strip()

    return ""


def normalize_question(item: Dict[str, Any]) -> str:
    for key in ("question", "input"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def to_turn_record(item: Dict[str, Any], source_name: str, source_index: int) -> Dict[str, Any]:
    context = normalize_context(item)
    question = normalize_question(item)
    answer = normalize_answer(item.get("answers"))

    if not question or not answer:
        raise ValueError(f"Missing question/answer in {source_name}[{source_index}]")

    prompt = (
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n"
    ).strip()

    return {
        "source_dataset": source_name,
        "source_index": source_index,
        "context": context,
        "question": question,
        "answer": answer,
        "prompt": prompt,
    }


def load_records(dataset_dir: Path, input_files: Iterable[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for file_name in input_files:
        path = dataset_dir / file_name
        data = load_json(path)
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON list")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            try:
                records.append(to_turn_record(item, file_name, idx))
            except ValueError:
                continue

    if not records:
        raise ValueError("No valid records found in the provided datasets")

    return records


def build_conversations(
    records: List[Dict[str, Any]],
    num_conversations: int,
    turns_per_conversation: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if turns_per_conversation <= 0:
        raise ValueError("turns_per_conversation must be positive")

    if len(records) < turns_per_conversation:
        raise ValueError(
            f"Need at least {turns_per_conversation} source records, got {len(records)}"
        )

    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)

    cursor = 0
    conversations = []

    for conv_id in range(num_conversations):
        picked = []
        used_keys = set()

        while len(picked) < turns_per_conversation:
            if cursor >= len(shuffled):
                rng.shuffle(shuffled)
                cursor = 0

            candidate = shuffled[cursor]
            cursor += 1
            key = (candidate["source_dataset"], candidate["source_index"])
            if key in used_keys:
                continue
            used_keys.add(key)
            picked.append(candidate)

        conversation = []
        for turn in picked:
            conversation.append({"from": "human", "value": turn["prompt"]})
            conversation.append({"from": "gpt", "value": turn["answer"]})

        conversations.append(
            {
                "id": f"augmented_sharegpt_{conv_id:04d}",
                "turns_per_conversation": turns_per_conversation,
                "sources": [
                    {
                        "dataset": turn["source_dataset"],
                        "index": turn["source_index"],
                    }
                    for turn in picked
                ],
                "conversations": conversation,
            }
        )

    return conversations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ShareGPT-style multi-turn conversations from augmented QA datasets."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the input dataset JSON files.",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=DEFAULT_INPUTS,
        help="Input JSON files to merge.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "sharegpt_multi_turn_augmented_300.json",
        help="Output path for the ShareGPT-style JSON dataset.",
    )
    parser.add_argument(
        "--num-conversations",
        type=int,
        default=300,
        help="Number of multi-turn conversations to generate.",
    )
    parser.add_argument(
        "--turns-per-conversation",
        type=int,
        default=3,
        help="How many QA samples to combine into one conversation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation.",
    )
    args = parser.parse_args()

    records = load_records(args.dataset_dir, args.inputs)
    conversations = build_conversations(
        records=records,
        num_conversations=args.num_conversations,
        turns_per_conversation=args.turns_per_conversation,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(conversations, f, ensure_ascii=False, indent=2)

    print(
        f"Built {len(conversations)} ShareGPT-style conversations "
        f"from {len(records)} normalized source records."
    )
    print(f"Output written to {args.output}")


if __name__ == "__main__":
    main()
