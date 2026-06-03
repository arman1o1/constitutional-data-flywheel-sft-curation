import unittest
import os
import shutil
from src.utils import extract_numerical_answer, load_dataset
from src.generator import LLMClient, MultiViewGenerator
from src.evaluator import ConstitutionalEvaluator
from src.flywheel import CurationFlywheel


class TestFlywheelComponents(unittest.TestCase):
    def setUp(self):
        self.client = LLMClient(backend="mock")
        self.generator = MultiViewGenerator(self.client)
        self.evaluator = ConstitutionalEvaluator(self.client)
        self.temp_output_dir = "temp_test_output"
        self.flywheel = CurationFlywheel(
            self.generator, 
            self.evaluator, 
            output_dir=self.temp_output_dir
        )

    def tearDown(self):
        # Clean up temporary test files
        if os.path.exists(self.temp_output_dir):
            shutil.rmtree(self.temp_output_dir)

    def test_numerical_extraction(self):
        # Test standard GSM8K style final line markers
        self.assertEqual(extract_numerical_answer("Solving. #### 15.5"), 15.5)
        self.assertEqual(extract_numerical_answer("The result is \\boxed{21}"), 21.0)
        
        # Test verbal declaration
        self.assertEqual(extract_numerical_answer("Therefore the final answer is 42"), 42.0)
        
        # Test fallback number extraction
        self.assertEqual(extract_numerical_answer("The number here is 100"), 100.0)

    def test_accuracy_evaluator(self):
        self.assertEqual(self.evaluator.check_accuracy("Answer: #### 10", 10.0), 1.0)
        self.assertEqual(self.evaluator.check_accuracy("Answer: #### 10", 10.005), 1.0) # Within 0.01 tolerance
        self.assertEqual(self.evaluator.check_accuracy("Answer: #### 10", 11.0), 0.0)

    def test_completeness_heuristics(self):
        # High completeness content
        high_completeness_sol = (
            "Step 1: First, calculate the cost. The cost is 3 * 20 = 60.\n"
            "Step 2: Second, calculate the sales revenue: 3 * 28 = 84.\n"
            "Step 3: Finally, we need to subtract the cost from sales: 84 - 60 = 24.\n"
            "Therefore, we get 24."
        )
        score = self.evaluator.check_completeness(high_completeness_sol)
        self.assertGreaterEqual(score, 0.7) # At least should score high

    def test_verification_heuristic(self):
        verif_sol = "Step 1: Solve equation.\nVerification Step:\nLet's check the result by working backwards. The answer matches."
        score = self.evaluator._heuristic_verification(verif_sol)
        self.assertGreaterEqual(score, 0.5)

    def test_novelty_heuristic(self):
        cot = "Step 1: Solve equation by multiplying 5 * 10 = 50."
        alt = "Alternative Method:\nWe can solve this differently using division. Let's work backwards from total: 50 / 10 = 5."
        score = self.evaluator._heuristic_novelty(cot, alt)
        self.assertGreater(score, 0.3)

    def test_curation_pipeline_run(self):
        problems = [
            {
                "question": "Maddox and Theo both bought 3 Polaroid Cameras, each sold at $20 per camera from Amazon, and decided to sell them on eBay. Maddox sold his cameras at $28 each, while Theo sold his cameras at $23 each. How much more profit did Maddox get from the sale of his cameras than Theo?",
                "ground_truth_answer": 15.0
            },
            {
                "question": "A baker is making bread according to a recipe that requires him to use 3 eggs for every 2 cups of flour. If the baker wants to use up the 6 cups of flour he has remaining in his pantry, how many eggs will he need to use?",
                "ground_truth_answer": 9.0
            }
        ]
        
        # Test curation with 100% threshold
        sft_data = self.flywheel.run_pipeline(problems, top_n_percent=1.0, save_intermediates=True)
        
        # Verify output files exist
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_dir, "generated_solutions.json")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_dir, "evaluation_results.json")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_dir, "curated_sft.jsonl")))
        
        # We expect both problems to have correct mock solutions, so they should be curated
        self.assertEqual(len(sft_data), 2)
        
        # Verify SFT structure
        for item in sft_data:
            self.assertIn("messages", item)
            self.assertEqual(len(item["messages"]), 2)
            self.assertEqual(item["messages"][0]["role"], "user")
            self.assertEqual(item["messages"][1]["role"], "assistant")
            self.assertIn("metadata", item)
            self.assertIn("composite_score", item["metadata"])


if __name__ == "__main__":
    unittest.main()
