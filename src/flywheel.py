import os
import json
from typing import List, Dict, Any, Optional
from tqdm import tqdm

from .generator import MultiViewGenerator
from .evaluator import ConstitutionalEvaluator
from .utils import save_json


class CurationFlywheel:
    """
    Orchestrates the Constitutional Data Flywheel:
      1. Batch-generates multi-view solutions (CoT, Verification, Alternative)
      2. Scores solutions across accuracy, completeness, verification, and novelty
      3. Filters out mathematically incorrect solutions (accuracy < 1.0)
      4. Selects the highest-scoring correct solution per problem
      5. Filters by top-N% composite score threshold
      6. Formats selected solutions into SFT chat format
      7. Exports intermediate logs and the final SFT dataset
    """
    def __init__(
        self,
        generator: MultiViewGenerator,
        evaluator: ConstitutionalEvaluator,
        output_dir: str = "output"
    ):
        self.generator = generator
        self.evaluator = evaluator
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run_pipeline(
        self,
        problems: List[Dict[str, Any]],
        top_n_percent: float = 1.0,  # Range: 0.0 to 1.0 (e.g. 0.8 = keep top 80%)
        weights: Optional[Dict[str, Any]] = None,
        save_intermediates: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Runs the curation flywheel pipeline.
        
        Args:
            problems: A list of dicts, each with keys 'question' and 'ground_truth_answer'
            top_n_percent: Keep only the top-N% of correct solutions by composite score
            weights: optional dictionary to override default scoring weights
            save_intermediates: Save generated views and detailed evaluations to files
            
        Returns:
            A list of SFT-formatted instances: [{"messages": [...]}]
        """
        raw_generations = []
        evaluations = []
        
        print(f"Starting Constitutional Flywheel curation on {len(problems)} problems...")
        
        # 1 & 2: Generation and Evaluation
        for idx, item in enumerate(tqdm(problems, desc="Generating & Evaluating Solutions")):
            question = item.get("question") or item.get("problem")
            # Handle float or string answers
            gt_answer = item.get("ground_truth_answer")
            if gt_answer is None:
                gt_answer = item.get("answer")
            
            try:
                gt_val = float(str(gt_answer).split("####")[-1].replace(",", "").strip())
            except (ValueError, TypeError, AttributeError):
                gt_val = 0.0
            
            # Generate the three views
            solutions = self.generator.generate_views(question)
            
            # Save raw generation for logging
            raw_generations.append({
                "index": idx,
                "problem": question,
                "ground_truth": gt_val,
                "solutions": solutions
            })
            
            # Evaluate the solutions
            eval_result = self.evaluator.evaluate_problem(question, gt_val, solutions, weights=weights)
            evaluations.append(eval_result)
            
        # 3 & 4: Correctness Filtering & Best View Selection
        best_correct_solutions = []
        
        for eval_item in evaluations:
            problem = eval_item["problem"]
            gt = eval_item["ground_truth"]
            solutions = eval_item["solutions"]
            
            # Keep only solutions where accuracy == 1.0
            correct_solutions = [s for s in solutions if s["scores"].get("accuracy", 0.0) >= 1.0]
            
            if not correct_solutions:
                continue  # Skip problems where no view arrived at the correct answer
                
            # Select the one with the highest composite score (pre-sorted by evaluate_problem)
            best_sol = correct_solutions[0]
            
            best_correct_solutions.append({
                "problem": problem,
                "ground_truth": gt,
                "template": best_sol["template"],
                "response": best_sol["response"],
                "scores": best_sol["scores"],
                "composite_score": best_sol["composite_score"]
            })
            
        # 5: Apply Top-N% Threshold Filtering
        # Sort all selected correct solutions by composite score descending
        best_correct_solutions.sort(key=lambda x: x["composite_score"], reverse=True)
        
        num_to_keep = int(len(best_correct_solutions) * top_n_percent)
        # Ensure we keep at least 1 if any exist
        if best_correct_solutions and num_to_keep == 0:
            num_to_keep = 1
            
        curated_solutions = best_correct_solutions[:num_to_keep]
        print(f"Flywheel Curation summary:")
        print(f"  - Total raw problems: {len(problems)}")
        print(f"  - Correct solutions found: {len(best_correct_solutions)}")
        print(f"  - Curated (Top {int(top_n_percent * 100)}%): {len(curated_solutions)}")

        # 6: Format to SFT Chat Structure
        # Messages structure: {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}
        sft_dataset = []
        for sol in curated_solutions:
            sft_dataset.append({
                "messages": [
                    {"role": "user", "content": sol["problem"]},
                    {"role": "assistant", "content": sol["response"]}
                ],
                "metadata": {
                    "template_source": sol["template"],
                    "scores": sol["scores"],
                    "composite_score": sol["composite_score"],
                    "ground_truth": sol["ground_truth"]
                }
            })
            
        # 7: Save Outputs
        if save_intermediates:
            gen_path = os.path.join(self.output_dir, "generated_solutions.json")
            eval_path = os.path.join(self.output_dir, "evaluation_results.json")
            sft_path = os.path.join(self.output_dir, "curated_sft.jsonl")
            
            save_json(raw_generations, gen_path)
            save_json(evaluations, eval_path)
            
            # Save SFT JSONL format
            with open(sft_path, 'w', encoding='utf-8') as f:
                for item in sft_dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"Saved SFT dataset to {sft_path}")
            
        return sft_dataset
