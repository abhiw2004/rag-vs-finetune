from __future__ import annotations

import json
import random
from pathlib import Path


def load_dataset(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix == ".csv":
        import pandas as pd
        df = pd.read_csv(path)
        data = df.to_dict(orient="records")
    elif suffix == ".jsonl":
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    else:
        print(f"Unsupported file format: {suffix}. Use .json, .jsonl, or .csv")
        sys.exit(1)
    return data


def validate_dataset(data: list[dict]) -> list[dict]:
    required = {"input", "expected_output"}
    clean = []
    for i, row in enumerate(data):
        if not required.issubset(row.keys()):
            print(f"  Warning: row {i} missing required fields, skipping")
            continue
        if not row["input"] or not row["expected_output"]:
            continue
        clean.append(row)
    return clean


def analyze_dataset(data: list[dict]) -> dict:
    labels = [d["expected_output"] for d in data]
    unique_labels = sorted(set(labels))
    label_counts = {l: labels.count(l) for l in unique_labels}
    categories = sorted(set(d.get("category", "unknown") for d in data))

    avg_input_len = sum(len(d["input"]) for d in data) / len(data)
    max_input_len = max(len(d["input"]) for d in data)

    return {
        "total_examples": len(data),
        "unique_labels": unique_labels,
        "label_count": len(unique_labels),
        "label_distribution": label_counts,
        "categories": categories,
        "avg_input_chars": round(avg_input_len),
        "max_input_chars": max_input_len,
    }


def split_dataset(data: list[dict], test_size: int, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = data.copy()
    rng.shuffle(shuffled)
    test_size = min(test_size, len(shuffled) // 3)
    return shuffled[test_size:], shuffled[:test_size]


def select_few_shot(train: list[dict], labels: list[str], n_per_class: int = 1) -> list[dict]:
    examples = []
    for label in labels:
        candidates = [d for d in train if d["expected_output"] == label]
        if candidates:
            examples.append(candidates[0])
    return examples


def build_system_prompt(task_description: str, labels: list[str]) -> str:
    label_str = ", ".join(labels)
    return (
        f"You are a classification specialist. Your task: {task_description}\n\n"
        f"Valid labels: {label_str}\n\n"
        f"Rules:\n"
        f"- Analyze the input carefully before classifying.\n"
        f"- Respond with ONLY a JSON object: {{\"label\": \"<one of: {label_str}>\", \"reasoning\": \"<one sentence>\"}}"
    )


def parse_response(raw: str, valid_labels: list[str]) -> str | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        pass
    else:
        label = parsed.get("label") or parsed.get("severity") or parsed.get("class")
        if label in valid_labels:
            return label
    for label in valid_labels:
        if label in raw:
            return label
    return None
