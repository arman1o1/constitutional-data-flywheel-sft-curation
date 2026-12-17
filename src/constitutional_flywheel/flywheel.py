"""Orchestrator for the Constitutional Data Flywheel curation pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from constitutional_flywheel.evaluator import ConstitutionalEvaluator
from constitutional_flywheel.generator import MultiViewGenerator
from constitutional_flywheel.utils import parse_ground_truth, save_json


def _iter_with_optional_progress(
    items: Sequence[dict[str, Any]],
    *,
    show_progress: bool,
) -> Iterable[dict[str, Any]]:
    if not show_progress:
        return items
    try:
        from tqdm import tqdm

        return tqdm(items, desc="Generating & Evaluating Solutions")
    except ImportError:
        return items


class CurationFlywheel:
    """Orchestrates multi-view generation, constitutional scoring, filtering, and SFT export."""

    def __init__(
        self,
        generator: MultiViewGenerator,
        evaluator: ConstitutionalEvaluator,
        output_dir: str | Path = "output",
    ) -> None:
        self.generator = generator
        self.evaluator = evaluator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.last_run_details: dict[str, Any] = {}

    def run_pipeline(
        self,
        problems: Sequence[dict[str, Any]],
        top_n_percent: float = 1.0,
        weights: dict[str, dict[str, float]] | None = None,
        save_intermediates: bool = True,
        *,
        show_progress: bool = False,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the end-to-end curation flywheel and return SFT chat records."""
        if not (0.0 <= top_n_percent <= 1.0):
            raise ValueError(f"top_n_percent must be between 0.0 and 1.0, got {top_n_percent}.")

        raw_generations: list[dict[str, Any]] = []
        evaluations: list[dict[str, Any]] = []
        total_problems = len(problems)

        print(f"Starting Constitutional Flywheel curation on {total_problems} problems...")

        iterator = _iter_with_optional_progress(problems, show_progress=show_progress)
        for idx, item in enumerate(iterator):
            question = str(item.get("question") or item.get("problem") or "").strip()
            if not question:
                continue

            raw_gt = (
                item["ground_truth_answer"]
                if item.get("ground_truth_answer") is not None
                else item.get("answer")
            )
            gt_val = parse_ground_truth(raw_gt)

            if progress_callback is not None:
                progress_callback(idx + 1, total_problems, question)

            solutions = self.generator.generate_views(question)
            raw_generations.append(
                {
                    "index": idx,
                    "problem": question,
                    "ground_truth": gt_val,
                    "solutions": solutions,
                }
            )

            eval_result = self.evaluator.evaluate_problem(
                question, gt_val, solutions, weights=weights
            )
            evaluations.append(eval_result)

        best_correct_solutions: list[dict[str, Any]] = []
        for eval_item in evaluations:
            correct_solutions = [
                sol for sol in eval_item["solutions"] if sol["scores"].get("accuracy", 0.0) >= 1.0
            ]
            if not correct_solutions:
                continue

            best_sol = correct_solutions[0]
            best_correct_solutions.append(
                {
                    "problem": eval_item["problem"],
                    "ground_truth": eval_item["ground_truth"],
                    "template": best_sol["template"],
                    "response": best_sol["response"],
                    "scores": best_sol["scores"],
                    "composite_score": best_sol["composite_score"],
                }
            )

        best_correct_solutions.sort(key=lambda item: item["composite_score"], reverse=True)

        if top_n_percent == 0.0 or not best_correct_solutions:
            num_to_keep = 0
        else:
            num_to_keep = max(1, int(len(best_correct_solutions) * top_n_percent))

        curated_solutions = best_correct_solutions[:num_to_keep]
        print("Flywheel Curation summary:")
        print(f"  - Total raw problems: {total_problems}")
        print(f"  - Correct solutions found: {len(best_correct_solutions)}")
        print(f"  - Curated (Top {int(top_n_percent * 100)}%): {len(curated_solutions)}")

        sft_dataset: list[dict[str, Any]] = [
            {
                "messages": [
                    {"role": "user", "content": sol["problem"]},
                    {"role": "assistant", "content": sol["response"]},
                ],
                "metadata": {
                    "template_source": sol["template"],
                    "scores": sol["scores"],
                    "composite_score": sol["composite_score"],
                    "ground_truth": sol["ground_truth"],
                },
            }
            for sol in curated_solutions
        ]

        if save_intermediates:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            save_json(raw_generations, self.output_dir / "generated_solutions.json")
            save_json(evaluations, self.output_dir / "evaluation_results.json")
            sft_path = self.output_dir / "curated_sft.jsonl"
            with sft_path.open("w", encoding="utf-8") as handle:
                for record in sft_dataset:
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Saved SFT dataset to {sft_path}")

        self.last_run_details = {
            "total_problems": total_problems,
            "correct_problems": len(best_correct_solutions),
            "curated_problems": len(curated_solutions),
            "sft_dataset": sft_dataset,
            "evaluations": evaluations,
            "best_correct": best_correct_solutions,
        }
        return sft_dataset
