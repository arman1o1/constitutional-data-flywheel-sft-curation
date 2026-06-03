import json
import re
import os
from typing import List, Dict, Any, Optional

def extract_numerical_answer(solution: str) -> Optional[float]:
    """
    Extracts the final numerical answer from a mathematical solution text using 
    regex patterns aligned with the course module.
    """
    patterns = [
        # Check standard answer tags (e.g., GSM8K's #### 42 or \boxed{42})
        r"####\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"\\boxed{([+-]?\d+(?:,\d{3})*(?:\.\d+)?)}",
        
        # Checking verbal declarations
        r"(?:The answer is|answer is|Therefore|final answer,?)\s*\\?\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"(?:So,?|Thus,?)\s*.*?\\?\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
        
        # Check equivalence signs
        r"=\s*\\?\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)(?:\s|\.|\n|$)",
        
        # Contextual keywords
        r"(?:got|has|have|total|profit|difference|more|needs?)\s*\\?\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:more|profit|dollars?|units?|eggs?|oranges?|cameras?|books?|\.|\n|$)",
    ]
    
    solution_lines = solution.strip().split('\n')
    
    # Priority 1: Check the last 3 lines with explicit patterns
    for line in reversed(solution_lines[-3:]):
        for pattern in patterns:
            matches = re.findall(pattern, line, re.IGNORECASE)
            if matches:
                try:
                    # Clear commas and convert to float
                    return float(matches[-1].replace(',', ''))
                except ValueError:
                    continue
                    
    # Priority 2: Check the whole solution with explicit patterns
    for pattern in patterns:
        matches = re.findall(pattern, solution, re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1].replace(',', ''))
            except ValueError:
                continue

    # Priority 3: Fallback - Extract the last raw number from the string
    all_numbers = re.findall(r'([+-]?\d+(?:,\d{3})*(?:\.\d+)?)', solution)
    if all_numbers:
        try:
            return float(all_numbers[-1].replace(',', ''))
        except ValueError:
            pass
            
    return None

def load_dataset(file_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Loads raw math problems. If no file path is provided or the file is missing,
    it falls back to downloading the GSM8K dataset using HF datasets, or load 
    a high-quality list of sample problems out-of-the-box.
    """
    # 1. Try local file if provided
    if file_path and os.path.exists(file_path):
        try:
            problems = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        problems.append(json.loads(line.strip()))
            print(f"Loaded {len(problems)} problems from local file: {file_path}")
            return problems
        except Exception as e:
            print(f"Failed to load local file {file_path}: {e}")

    # 2. Try loading from course parent directories
    default_paths = [
        "c:/Users/admin/Downloads/Coursera/Machine Learning/Fine-tuning & RL for LLMs- Intro to Post-training course/projects/GSM8K_dataset.jsonl",
        "c:/Users/admin/Downloads/Coursera/Machine Learning/Fine-tuning & RL for LLMs- Intro to Post-training course/Module 4- Data Driven Post-Training/M4_G1_mathreasoning_student/GSM8K_dataset.jsonl"
    ]
    for dp in default_paths:
        if os.path.exists(dp):
            try:
                problems = []
                with open(dp, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            problems.append(json.loads(line.strip()))
                print(f"Loaded {len(problems)} problems from default course path: {dp}")
                return problems
            except Exception:
                pass

    # 3. Fallback: Load HF datasets if available
    try:
        from datasets import load_dataset as hf_load_dataset
        print("Fetching GSM8K from Hugging Face datasets...")
        dataset = hf_load_dataset("gsm8k", "main", split="train")
        problems = []
        for i, row in enumerate(dataset):
            # parse answer from format '.... #### 42'
            answer_text = row['answer']
            gt_answer = None
            gt_str = None
            if '####' in answer_text:
                gt_str = answer_text.split('####')[-1].strip()
                try:
                    gt_answer = float(gt_str.replace(',', ''))
                except ValueError:
                    pass
            problems.append({
                "question": row['question'],
                "answer": answer_text,
                "ground_truth_answer": gt_answer if gt_answer is not None else gt_str
            })
        print(f"Loaded {len(problems)} problems from Hugging Face Hub.")
        return problems
    except Exception as e:
        print(f"Hugging Face datasets fallback failed or unavailable: {e}")
        
    # 4. Hardcoded high-quality fallbacks to ensure working out-of-the-box
    print("Loading hardcoded fallback math problems...")
    return [
        {
            "question": "Maddox and Theo both bought 3 Polaroid Cameras, each sold at $20 per camera from Amazon, and decided to sell them on eBay. Maddox sold his cameras at $28 each, while Theo sold his cameras at $23 each. How much more profit did Maddox get from the sale of his cameras than Theo?",
            "ground_truth_answer": 15.0
        },
        {
            "question": "A baker is making bread according to a recipe that requires him to use 3 eggs for every 2 cups of flour. If the baker wants to use up the 6 cups of flour he has remaining in his pantry, how many eggs will he need to use?",
            "ground_truth_answer": 9.0
        },
        {
            "question": "Sam bought 4 books for $15 each and 2 notebooks for $5 each. If he gave the cashier a $100 bill, how much change should he receive?",
            "ground_truth_answer": 30.0
        },
        {
            "question": "A rectangle has a length of 10 cm and a width of 5 cm. If both the length and width are increased by 20%, what is the new area of the rectangle in square centimeters?",
            "ground_truth_answer": 72.0
        },
        {
            "question": "A garden has 20 rows of flowers, with 15 flowers in each row. If 30% of the flowers are roses and the rest are tulips, how many tulips are in the garden?",
            "ground_truth_answer": 210.0
        }
    ]

def save_json(data: Any, filepath: str) -> None:
    """Save data to JSON file with directory auto-creation"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"Saved results to {filepath}")
