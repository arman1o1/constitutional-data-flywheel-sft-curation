"""Constitutional evaluator for Accuracy, Completeness, Verification, and Novelty."""

from __future__ import annotations

import re
from typing import Any

from constitutional_flywheel.generator import LLMClient
from constitutional_flywheel.utils import extract_numerical_answer

_DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "cot": {"accuracy": 0.6, "completeness": 0.4},
    "verification": {"accuracy": 0.5, "completeness": 0.3, "verification": 0.2},
    "alternative": {"accuracy": 0.5, "completeness": 0.3, "novelty": 0.2},
}

_STEP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"step \d+",
        r"\bfirst\b",
        r"\bsecond\b",
        r"\bthird\b",
        r"\bnext\b",
        r"\bthen\b",
        r"\bfinally\b",
        r"\bcalculate\b",
        r"\bfind\b",
        r"\bdetermine\b",
        r"\bmultiply\b",
        r"\bdivide\b",
        r"\badd\b",
        r"\bsubtract\b",
    )
)
_CALC_RE = re.compile(r"\d+(?:\.\d+)?\s*[+\-*/×÷]\s*\d+(?:\.\d+)?\s*=\s*\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z]+")
_SCORE_RE = re.compile(r"(\d*\.?\d+)")


class ConstitutionalEvaluator:
    """Evaluates generated math solutions against four constitutional principles."""

    PRINCIPLES: dict[str, str] = {
        "accuracy": "The solution must arrive at the correct numerical answer.",
        "completeness": "The solution must show all intermediate calculation steps and reasoning.",
        "verification": "The solution must include a sanity-check or verification step.",
        "novelty": "The alternative solution must use a genuinely different mathematical approach.",
    }

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client

    def check_accuracy(self, solution: str, ground_truth: float | None) -> float:
        """Return 1.0 if the extracted numerical answer matches ``ground_truth`` within 0.01."""
        if ground_truth is None:
            return 0.0
        extracted = extract_numerical_answer(solution)
        if extracted is None:
            return 0.0
        return 1.0 if abs(extracted - ground_truth) < 0.01 else 0.0

    def check_completeness(self, solution: str) -> float:
        """Heuristic completeness score in ``[0.0, 1.0]`` based on steps, calculations, and connectors."""
        lower = solution.lower()
        score = 0.0

        step_count = sum(len(pattern.findall(lower)) for pattern in _STEP_PATTERNS)
        if step_count >= 5:
            score += 0.4
        elif step_count >= 3:
            score += 0.3
        elif step_count >= 1:
            score += 0.2

        calc_count = len(_CALC_RE.findall(solution))
        if calc_count >= 3:
            score += 0.3
        elif calc_count >= 1:
            score += 0.2

        connectors = ("because", "since", "so", "therefore", "this means", "we need to")
        conn_count = sum(1 for c in connectors if c in lower)
        if conn_count >= 3:
            score += 0.3
        elif conn_count >= 1:
            score += 0.2

        return min(score, 1.0)

    def check_verification(self, problem: str, solution: str) -> float:
        """Score ``[0.0, 1.0]`` for whether the solution includes answer verification."""
        if self.llm and self.llm.backend != "mock":
            return self._llm_judge_verification(problem, solution)
        return self._heuristic_verification(solution)

    def _heuristic_verification(self, solution: str) -> float:
        lower = solution.lower()
        keywords = (
            "verification",
            "verify",
            "sanity check",
            "double-check",
            "double check",
            "let's check",
            "checking",
            "confirm",
            "the results match",
            "matches",
            "cross-check",
            "plug",
        )
        hits = sum(1 for k in keywords if k in lower)
        if hits >= 3:
            return 1.0
        if hits >= 2:
            return 0.8
        if hits >= 1:
            return 0.5
        return 0.0

    def _llm_judge_verification(self, problem: str, solution: str) -> float:
        assert self.llm is not None
        prompt = (
            "Evaluate whether the following math solution includes a proper "
            "verification or sanity-check step.\n"
            "Score 1.0 if it explicitly verifies the answer (e.g., plugging it "
            "back in, working backwards, or checking constraints).\n"
            "Score 0.5 if it mentions checking but doesn't actually perform it.\n"
            "Score 0.0 if there is no verification at all.\n\n"
            f"Problem: {problem}\n\n"
            f"Solution:\n{solution}\n\n"
            "Respond with ONLY a single number between 0.0 and 1.0."
        )
        return self._parse_llm_score(self.llm.generate(prompt, temperature=0.1, max_tokens=20))

    def check_novelty(self, cot_solution: str, alt_solution: str) -> float:
        """Score ``[0.0, 1.0]`` for whether the alternative uses a genuinely different approach."""
        if self.llm and self.llm.backend != "mock":
            return self._llm_judge_novelty(cot_solution, alt_solution)
        return self._heuristic_novelty(cot_solution, alt_solution)

    def _heuristic_novelty(self, cot: str, alt: str) -> float:
        cot_words = set(_WORD_RE.findall(cot.lower()))
        alt_words = set(_WORD_RE.findall(alt.lower()))
        if not cot_words or not alt_words:
            return 0.5
        overlap = len(cot_words & alt_words) / max(len(cot_words), len(alt_words))
        novelty = max(0.0, min(1.0, 1.0 - overlap))
        novelty_signals = (
            "alternative",
            "different approach",
            "another way",
            "working backwards",
            "visual",
            "unit rate",
            "ratio",
        )
        if any(signal in alt.lower() for signal in novelty_signals):
            novelty = min(1.0, novelty + 0.3)
        return round(novelty, 3)

    def _llm_judge_novelty(self, cot_solution: str, alt_solution: str) -> float:
        assert self.llm is not None
        prompt = (
            "Compare the two math solutions below.\n"
            "Score 1.0 if the Alternative uses a genuinely different mathematical "
            "approach (e.g., working backwards, different operations, visual reasoning).\n"
            "Score 0.5 if the approach is somewhat different but shares most steps.\n"
            "Score 0.0 if the Alternative is essentially the same method reworded.\n\n"
            f"Original Solution:\n{cot_solution}\n\n"
            f"Alternative Solution:\n{alt_solution}\n\n"
            "Respond with ONLY a single number between 0.0 and 1.0."
        )
        return self._parse_llm_score(self.llm.generate(prompt, temperature=0.1, max_tokens=20))

    @staticmethod
    def _parse_llm_score(response: str) -> float:
        """Extract the first float from an LLM judge response and clamp to ``[0.0, 1.0]``."""
        numbers = _SCORE_RE.findall(response)
        if numbers:
            val = float(numbers[0])
            return min(max(val, 0.0), 1.0)
        return 0.5

    def evaluate_problem(
        self,
        problem: str,
        ground_truth: float | None,
        solutions: dict[str, dict[str, str]],
        weights: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate all generated views for a problem and return them ranked by composite score."""
        # Deep-copy defaults so per-call weight overrides never mutate shared state
        merged_weights = {k: dict(v) for k, v in _DEFAULT_WEIGHTS.items()}
        if weights:
            for key, overrides in weights.items():
                if key in merged_weights:
                    merged_weights[key].update(overrides)

        evaluated: list[dict[str, Any]] = []
        for template_key, sol_data in solutions.items():
            response = sol_data["response"]
            accuracy = self.check_accuracy(response, ground_truth)
            completeness = self.check_completeness(response)

            if template_key == "cot":
                scores = {"accuracy": accuracy, "completeness": completeness}
                w = merged_weights["cot"]
                composite = (
                    w.get("accuracy", 0.6) * accuracy + w.get("completeness", 0.4) * completeness
                )
            elif template_key == "verification":
                verification = self.check_verification(problem, response)
                scores = {
                    "accuracy": accuracy,
                    "completeness": completeness,
                    "verification": verification,
                }
                w = merged_weights["verification"]
                composite = (
                    w.get("accuracy", 0.5) * accuracy
                    + w.get("completeness", 0.3) * completeness
                    + w.get("verification", 0.2) * verification
                )
            elif template_key == "alternative":
                cot_response = solutions.get("cot", {}).get("response", "")
                novelty = self.check_novelty(cot_response, response)
                scores = {
                    "accuracy": accuracy,
                    "completeness": completeness,
                    "novelty": novelty,
                }
                w = merged_weights["alternative"]
                composite = (
                    w.get("accuracy", 0.5) * accuracy
                    + w.get("completeness", 0.3) * completeness
                    + w.get("novelty", 0.2) * novelty
                )
            else:
                scores = {"accuracy": accuracy, "completeness": completeness}
                composite = 0.6 * accuracy + 0.4 * completeness

            evaluated.append(
                {
                    "template": template_key,
                    "scores": {k: round(v, 3) for k, v in scores.items()},
                    "composite_score": round(composite, 3),
                    "response": response,
                }
            )

        evaluated.sort(key=lambda item: item["composite_score"], reverse=True)
        for rank_idx, entry in enumerate(evaluated, start=1):
            entry["rank"] = rank_idx

        return {
            "problem": problem,
            "ground_truth": ground_truth,
            "solutions": evaluated,
        }
