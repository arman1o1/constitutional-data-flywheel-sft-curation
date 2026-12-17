"""Headless CLI entrypoint for running the Constitutional Data Flywheel."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from constitutional_flywheel.evaluator import ConstitutionalEvaluator
from constitutional_flywheel.flywheel import CurationFlywheel
from constitutional_flywheel.generator import LLMClient, MultiViewGenerator
from constitutional_flywheel.utils import load_dataset


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for headless batch curation."""
    parser = argparse.ArgumentParser(
        description="Run the Constitutional Data Flywheel batch SFT curation pipeline."
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "openai", "ollama", "transformers"),
        default="mock",
        help="LLM backend for multi-view generation and judging.",
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="mock-model",
        help="Model identifier for the selected backend.",
    )
    parser.add_argument(
        "--dataset-path",
        "--dataset_path",
        type=Path,
        default=None,
        help="Optional local JSONL dataset path (defaults to GSM8K or built-in fallbacks).",
    )
    parser.add_argument(
        "--no-hf-fallback",
        action="store_true",
        help="Skip Hugging Face GSM8K download and use built-in fallback problems if no file is given.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of problems to process (<= 0 processes all).",
    )
    parser.add_argument(
        "--top-n-percent",
        "--top_n_percent",
        type=float,
        default=0.8,
        help="Fraction of highest-scoring correct solutions to retain (0.0 to 1.0).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory where curated_sft.jsonl and logs will be saved.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the curation flywheel from the command line."""
    args = parse_args(argv)
    problems = load_dataset(args.dataset_path, allow_hf_fallback=not args.no_hf_fallback)
    if args.limit > 0:
        problems = problems[: args.limit]

    client = LLMClient(backend=args.backend, model_name=args.model_name)
    generator = MultiViewGenerator(client)
    evaluator = ConstitutionalEvaluator(client)
    flywheel = CurationFlywheel(generator, evaluator, output_dir=args.output_dir)

    flywheel.run_pipeline(
        problems,
        top_n_percent=args.top_n_percent,
        save_intermediates=True,
        show_progress=True,
    )


if __name__ == "__main__":
    main()
