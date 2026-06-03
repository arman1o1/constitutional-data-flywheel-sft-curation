import re
from typing import Optional

from .utils import extract_numerical_answer
from .generator import LLMClient


class ConstitutionalEvaluator:
    """
    Evaluates generated math solutions against four constitutional principles:
      1. Accuracy  – numerical correctness vs ground truth
      2. Completeness – presence of intermediate steps / reasoning
      3. Verification – whether the solution includes a sanity-check step
      4. Novelty – whether an alternative solution uses a genuinely different method
    """

    PRINCIPLES = {
        "accuracy": "The solution must arrive at the correct numerical answer.",
        "completeness": "The solution must show all intermediate calculation steps and reasoning.",
        "verification": "The solution must include a sanity-check or verification step.",
        "novelty": "The alternative solution must use a genuinely different mathematical approach.",
    }

    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Args:
            llm_client: An LLMClient used for LLM-as-a-judge assessments
                        (verification & novelty). If None, those checks
                        fall back to heuristic scoring.
        """
        self.llm = llm_client

    # ------------------------------------------------------------------
    # Principle 1 – Accuracy
    # ------------------------------------------------------------------
    def check_accuracy(self, solution: str, ground_truth: float) -> float:
        """Binary 1.0 / 0.0 – does the extracted answer match ground truth?"""
        extracted = extract_numerical_answer(solution)
        if extracted is None:
            return 0.0
        return 1.0 if abs(extracted - ground_truth) < 0.01 else 0.0

    # ------------------------------------------------------------------
    # Principle 2 – Completeness
    # ------------------------------------------------------------------
    def check_completeness(self, solution: str) -> float:
        """
        Heuristic completeness score (0.0 – 1.0).
        Awards partial credit for:
          • step indicators  (up to 0.4)
          • intermediate calculations  (up to 0.3)
          • explanatory connectors  (up to 0.3)
        """
        lower = solution.lower()
        score = 0.0

        # --- step indicators ---
        step_patterns = [
            r'step \d+', r'\bfirst\b', r'\bsecond\b', r'\bthird\b',
            r'\bnext\b', r'\bthen\b', r'\bfinally\b',
            r'\bcalculate\b', r'\bfind\b', r'\bdetermine\b',
            r'\bmultiply\b', r'\bdivide\b', r'\badd\b', r'\bsubtract\b',
        ]
        step_count = sum(len(re.findall(p, lower)) for p in step_patterns)
        if step_count >= 5:
            score += 0.4
        elif step_count >= 3:
            score += 0.3
        elif step_count >= 1:
            score += 0.2

        # --- intermediate calculations (e.g. "3 * 20 = 60") ---
        calc_pattern = r'\d+(?:\.\d+)?\s*[+\-*/×÷]\s*\d+(?:\.\d+)?\s*=\s*\d+(?:\.\d+)?'
        calc_count = len(re.findall(calc_pattern, solution))
        if calc_count >= 3:
            score += 0.3
        elif calc_count >= 1:
            score += 0.2

        # --- explanatory connectors ---
        connectors = ['because', 'since', 'so', 'therefore', 'this means', 'we need to']
        conn_count = sum(1 for c in connectors if c in lower)
        if conn_count >= 3:
            score += 0.3
        elif conn_count >= 1:
            score += 0.2

        return min(score, 1.0)

    # ------------------------------------------------------------------
    # Principle 3 – Verification (LLM-as-a-judge or heuristic)
    # ------------------------------------------------------------------
    def check_verification(self, problem: str, solution: str) -> float:
        """Score 0.0–1.0 for whether the solution includes answer verification."""
        if self.llm and self.llm.backend != "mock":
            return self._llm_judge_verification(problem, solution)
        return self._heuristic_verification(solution)

    def _heuristic_verification(self, solution: str) -> float:
        """Keyword-based fallback for verification detection."""
        lower = solution.lower()
        keywords = [
            'verification', 'verify', 'sanity check', 'double-check',
            'double check', 'let\'s check', 'checking', 'confirm',
            'the results match', 'matches', 'cross-check', 'plug',
        ]
        hits = sum(1 for k in keywords if k in lower)
        if hits >= 3:
            return 1.0
        elif hits >= 2:
            return 0.8
        elif hits >= 1:
            return 0.5
        return 0.0

    def _llm_judge_verification(self, problem: str, solution: str) -> float:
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

    # ------------------------------------------------------------------
    # Principle 4 – Novelty (LLM-as-a-judge or heuristic)
    # ------------------------------------------------------------------
    def check_novelty(self, cot_solution: str, alt_solution: str) -> float:
        """Score 0.0–1.0 for whether the alternative uses a different approach."""
        if self.llm and self.llm.backend != "mock":
            return self._llm_judge_novelty(cot_solution, alt_solution)
        return self._heuristic_novelty(cot_solution, alt_solution)

    def _heuristic_novelty(self, cot: str, alt: str) -> float:
        """Simple word-overlap heuristic; lower overlap → higher novelty."""
        cot_words = set(re.findall(r'[a-z]+', cot.lower()))
        alt_words = set(re.findall(r'[a-z]+', alt.lower()))
        if not cot_words or not alt_words:
            return 0.5
        overlap = len(cot_words & alt_words) / max(len(cot_words), len(alt_words))
        # low overlap ≈ high novelty
        novelty = max(0.0, min(1.0, 1.0 - overlap))
        # boost if alt explicitly signals a different method
        novelty_signals = ['alternative', 'different approach', 'another way',
                           'working backwards', 'visual', 'unit rate', 'ratio']
        if any(s in alt.lower() for s in novelty_signals):
            novelty = min(1.0, novelty + 0.3)
        return round(novelty, 3)

    def _llm_judge_novelty(self, cot_solution: str, alt_solution: str) -> float:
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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_llm_score(response: str) -> float:
        """Extract the first float from an LLM response, clamp to [0, 1]."""
        numbers = re.findall(r'(\d*\.?\d+)', response)
        if numbers:
            val = float(numbers[0])
            return min(max(val, 0.0), 1.0)
        return 0.5  # safe fallback

    # ------------------------------------------------------------------
    # Full evaluation of one problem's three solutions
    # ------------------------------------------------------------------
    def evaluate_problem(self, problem: str, ground_truth: float,
                         solutions: dict, weights: Optional[dict] = None) -> dict:
        """
        Args:
            problem: the math question text
            ground_truth: the correct numerical answer
            solutions: dict with keys 'cot', 'verification', 'alternative',
                       each mapping to {'prompt': ..., 'response': ...}
            weights: optional dictionary to override default scoring weights.
                     Format:
                     {
                         "cot": {"accuracy": 0.6, "completeness": 0.4},
                         "verification": {"accuracy": 0.5, "completeness": 0.3, "verification": 0.2},
                         "alternative": {"accuracy": 0.5, "completeness": 0.3, "novelty": 0.2}
                     }
        Returns:
            dict with per-solution scores + composite scores, sorted by rank.
        """
        evaluated = []
        
        # Default weights
        default_w = {
            "cot": {"accuracy": 0.6, "completeness": 0.4},
            "verification": {"accuracy": 0.5, "completeness": 0.3, "verification": 0.2},
            "alternative": {"accuracy": 0.5, "completeness": 0.3, "novelty": 0.2}
        }
        
        # Merge user weights with defaults if provided
        w = default_w.copy()
        if weights:
            for k, v in weights.items():
                if k in w:
                    w[k].update(v)

        for template_key, sol_data in solutions.items():
            response = sol_data["response"]
            accuracy = self.check_accuracy(response, ground_truth)
            completeness = self.check_completeness(response)

            if template_key == "cot":
                scores = {"accuracy": accuracy, "completeness": completeness}
                w_acc = w["cot"].get("accuracy", 0.6)
                w_comp = w["cot"].get("completeness", 0.4)
                composite = w_acc * accuracy + w_comp * completeness

            elif template_key == "verification":
                verification = self.check_verification(problem, response)
                scores = {"accuracy": accuracy, "completeness": completeness,
                          "verification": verification}
                w_acc = w["verification"].get("accuracy", 0.5)
                w_comp = w["verification"].get("completeness", 0.3)
                w_ver = w["verification"].get("verification", 0.2)
                composite = w_acc * accuracy + w_comp * completeness + w_ver * verification

            elif template_key == "alternative":
                cot_response = solutions.get("cot", {}).get("response", "")
                novelty = self.check_novelty(cot_response, response)
                scores = {"accuracy": accuracy, "completeness": completeness,
                          "novelty": novelty}
                w_acc = w["alternative"].get("accuracy", 0.5)
                w_comp = w["alternative"].get("completeness", 0.3)
                w_nov = w["alternative"].get("novelty", 0.2)
                composite = w_acc * accuracy + w_comp * completeness + w_nov * novelty

            else:
                scores = {"accuracy": accuracy, "completeness": completeness}
                composite = 0.6 * accuracy + 0.4 * completeness

            evaluated.append({
                "template": template_key,
                "scores": {k: round(v, 3) for k, v in scores.items()},
                "composite_score": round(composite, 3),
                "response": response,
            })

        # rank by composite score descending
        evaluated.sort(key=lambda x: x["composite_score"], reverse=True)
        for i, e in enumerate(evaluated):
            e["rank"] = i + 1

        return {
            "problem": problem,
            "ground_truth": ground_truth,
            "solutions": evaluated,
        }
