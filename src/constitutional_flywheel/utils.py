"""Dataset loading, numerical answer extraction, and JSON persistence helpers."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

_NUMBER_BODY = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_EXPLICIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"####\s*[$€£]?\s*([+-]?{_NUMBER_BODY})\s*%?", re.IGNORECASE),
    re.compile(rf"\\boxed\{{\s*[$€£]?\s*([+-]?{_NUMBER_BODY})\s*%?\s*\}}", re.IGNORECASE),
    re.compile(
        rf"(?:the answer is|answer is|therefore|final answer,?)\s*\\?[$€£]?\s*([+-]?{_NUMBER_BODY})",
        re.IGNORECASE,
    ),
    re.compile(rf"(?:so,?|thus,?)\s*.*?\\?[$€£]?\s*([+-]?{_NUMBER_BODY})", re.IGNORECASE),
    re.compile(rf"=\s*\\?[$€£]?\s*([+-]?{_NUMBER_BODY})(?:\s|\.|\n|$)", re.IGNORECASE),
    re.compile(
        rf"(?:got|has|have|total|profit|difference|more|needs?)\s*\\?[$€£]?\s*([+-]?{_NUMBER_BODY})"
        r"\s*(?:more|profit|dollars?|units?|eggs?|oranges?|cameras?|books?|\.|\n|$)",
        re.IGNORECASE,
    ),
)
_STANDALONE_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9_])([+-]?{_NUMBER_BODY})")

FALLBACK_PROBLEMS: list[dict[str, Any]] = [
    {
        "question": (
            "Maddox and Theo both bought 3 Polaroid Cameras, each sold at $20 per camera "
            "from Amazon, and decided to sell them on eBay. Maddox sold his cameras at $28 "
            "each, while Theo sold his cameras at $23 each. How much more profit did Maddox "
            "get from the sale of his cameras than Theo?"
        ),
        "ground_truth_answer": 15.0,
    },
    {
        "question": (
            "A baker is making bread according to a recipe that requires him to use 3 eggs "
            "for every 2 cups of flour. If the baker wants to use up the 6 cups of flour he "
            "has remaining in his pantry, how many eggs will he need to use?"
        ),
        "ground_truth_answer": 9.0,
    },
    {
        "question": (
            "Sam bought 4 books for $15 each and 2 notebooks for $5 each. If he gave the "
            "cashier a $100 bill, how much change should he receive?"
        ),
        "ground_truth_answer": 30.0,
    },
    {
        "question": (
            "A rectangle has a length of 10 cm and a width of 5 cm. If both the length and "
            "width are increased by 20%, what is the new area of the rectangle in square centimeters?"
        ),
        "ground_truth_answer": 72.0,
    },
    {
        "question": (
            "A garden has 20 rows of flowers, with 15 flowers in each row. If 30% of the "
            "flowers are roses and the rest are tulips, how many tulips are in the garden?"
        ),
        "ground_truth_answer": 210.0,
    },
]


def _parse_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def extract_numerical_answer(solution: str | None) -> float | None:
    """Extract the final numerical answer from a mathematical solution string."""
    if not solution:
        return None

    solution_lines = solution.strip().splitlines()

    # Priority 1: Check the last 3 lines with explicit patterns
    for line in reversed(solution_lines[-3:]):
        for pattern in _EXPLICIT_PATTERNS:
            matches = pattern.findall(line)
            if matches:
                parsed = _parse_float(matches[-1])
                if parsed is not None:
                    return parsed

    # Priority 2: Check the full solution with explicit patterns
    for pattern in _EXPLICIT_PATTERNS:
        matches = pattern.findall(solution)
        if matches:
            parsed = _parse_float(matches[-1])
            if parsed is not None:
                return parsed

    # Priority 3: Fallback to last standalone number (ignoring word-attached hyphens like step-2)
    all_numbers = _STANDALONE_NUMBER_RE.findall(solution)
    if all_numbers:
        return _parse_float(all_numbers[-1])

    return None


def parse_ground_truth(value: Any) -> float | None:
    """Parse a ground-truth answer from a numeric value or GSM8K/text answer string."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return extract_numerical_answer(str(value))


def load_dataset(
    file_path: str | Path | None = None,
    *,
    allow_hf_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Load raw math problems from a local JSONL file, ``FLYWHEEL_DATASET_PATH``, HF GSM8K, or built-in fallbacks."""
    candidate = file_path or os.getenv("FLYWHEEL_DATASET_PATH")
    if candidate:
        path = Path(candidate)
        if path.exists():
            problems: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped:
                        problems.append(json.loads(stripped))
            print(f"Loaded {len(problems)} problems from local file: {path}")
            return problems

    if allow_hf_fallback:
        try:
            from datasets import load_dataset as hf_load_dataset

            print("Fetching GSM8K from Hugging Face datasets...")
            dataset = hf_load_dataset("gsm8k", "main", split="train")
            problems = []
            for row in dataset:
                answer_text = row["answer"]
                gt_answer = parse_ground_truth(answer_text)
                problems.append(
                    {
                        "question": row["question"],
                        "answer": answer_text,
                        "ground_truth_answer": gt_answer,
                    }
                )
            print(f"Loaded {len(problems)} problems from Hugging Face Hub.")
            return problems
        except Exception as exc:
            print(f"Hugging Face datasets fallback unavailable: {exc}")

    print("Loading built-in fallback math problems...")
    return [dict(item) for item in FALLBACK_PROBLEMS]


def save_json(data: Any, filepath: str | Path) -> Path:
    """Save JSON data to disk, creating parent directories safely even for bare filenames."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved results to {path}")
    return path
