import os
import requests
import json
from typing import List, Dict, Any, Optional

class LLMClient:
    """
    Unified client abstraction that supports Ollama (local), OpenAI (API), 
    Hugging Face local models, or a fallback Mock Generator.
    """
    def __init__(self, backend: str = "mock", model_name: str = "mock-model", api_key: Optional[str] = None):
        self.backend = backend.lower()
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        
        # Local Transformers initialization (lazy loading to prevent import errors)
        self.pipeline = None
        
        if self.backend == "transformers":
            self._init_transformers()
            
    def _init_transformers(self):
        try:
            import torch
            from transformers import pipeline
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Initializing local Transformers pipeline with {self.model_name} on {device}...")
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto" if device == "cuda" else None,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )
        except Exception as e:
            print(f"Failed to initialize Transformers: {e}. Falling back to mock backend.")
            self.backend = "mock"

    def generate(self, prompt: str, temperature: float = 0.3, max_tokens: int = 600) -> str:
        """Generates a text response based on a prompt and configuration"""
        if self.backend == "mock":
            return self._generate_mock(prompt)
            
        elif self.backend == "openai":
            if not self.api_key:
                return "Error: OpenAI API Key missing. Set OPENAI_API_KEY environment variable."
            try:
                # Direct API post request to avoid strict dependency versions
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}"
                }
                data = {
                    "model": self.model_name if self.model_name != "mock-model" else "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
                r = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=30)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"].strip()
                else:
                    return f"OpenAI API Error: {r.status_code} - {r.text}"
            except Exception as e:
                return f"Error calling OpenAI API: {e}"
                
        elif self.backend == "ollama":
            try:
                model = self.model_name if self.model_name != "mock-model" else "llama3.2:3b"
                data = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    },
                    "stream": False
                }
                r = requests.post(self.ollama_url, json=data, timeout=30)
                if r.status_code == 200:
                    return r.json()["message"]["content"].strip()
                else:
                    return f"Ollama API Error: {r.status_code} - {r.text}. Is Ollama running on {self.ollama_url}?"
            except Exception as e:
                return f"Error connecting to Ollama at {self.ollama_url}: {e}. Make sure Ollama is running (`ollama serve`)."
                
        elif self.backend == "transformers":
            if not self.pipeline:
                return "Error: local transformers pipeline not initialized."
            try:
                # Chat template format
                messages = [{"role": "user", "content": prompt}]
                # Hugging Face pipelines support direct chat formats
                outputs = self.pipeline(
                    messages, 
                    max_new_tokens=max_tokens, 
                    temperature=temperature, 
                    do_sample=True
                )
                return outputs[0]["generated_text"][-1]["content"].strip()
            except Exception as e:
                return f"Error running local transformers inference: {e}"
                
        return "Unknown backend specified."

    def _generate_mock(self, prompt: str) -> str:
        """
        Generates realistic high-quality mathematical solutions using template-based
        mock solvers. This enables dashboard demo functionality without model dependencies.
        """
        # Find problem context
        problem_marker = "Problem: "
        problem_text = ""
        if problem_marker in prompt:
            problem_text = prompt.split(problem_marker)[-1].strip()
        elif "math problem:" in prompt.lower():
            # For alternative prompt, find the problem
            problem_text = prompt.split("Here is a math problem:\n")[-1].split("\n\nHere is one way to solve it:")[0].strip()

        # Maddox and Theo camera problem
        if "maddox" in problem_text.lower() or "cameras" in problem_text.lower():
            if "alternative" in prompt.lower():
                return (
                    "Here is an alternative approach to the camera problem:\n"
                    "Let's focus on the difference in the profit margin per camera directly rather than calculating individual revenues.\n"
                    "Step 1: Determine the selling price margin difference between Maddox and Theo.\n"
                    "Maddox's price margin: $28 - $20 = $8 profit per camera.\n"
                    "Theo's price margin: $23 - $20 = $3 profit per camera.\n"
                    "Profit margin difference per camera: $8 - $3 = $5.\n"
                    "Step 2: Multiply the margin difference by the number of cameras (3).\n"
                    "Total profit difference: $5 * 3 = $15.\n"
                    "Therefore, Maddox got $15 more profit than Theo.\n"
                    "#### 15.0"
                )
            elif "verification" in prompt.lower():
                return (
                    "Let's calculate the total revenue and costs for both sellers.\n"
                    "1. Calculate Maddox's profit:\n"
                    "Maddox bought 3 cameras at $20 each. Cost = 3 * 20 = $60.\n"
                    "Maddox sold 3 cameras at $28 each. Revenue = 3 * 28 = $84.\n"
                    "Maddox's profit = $84 - $60 = $24.\n"
                    "2. Calculate Theo's profit:\n"
                    "Theo bought 3 cameras at $20 each. Cost = 3 * 20 = $60.\n"
                    "Theo sold 3 cameras at $23 each. Revenue = 3 * 23 = $69.\n"
                    "Theo's profit = $69 - $60 = $9.\n"
                    "3. Find the difference:\n"
                    "Profit difference = Maddox's profit - Theo's profit = $24 - $9 = $15.\n"
                    "Verification Step:\n"
                    "Let's check using selling price difference: Maddox sold at $28, Theo at $23. The difference is $5 per camera.\n"
                    "Multiply by 3 cameras: $5 * 3 = $15. The results match.\n"
                    "#### 15.0"
                )
            else: # Standard CoT
                return (
                    "To find out how much more profit Maddox got from the sale of his cameras than Theo, let's compute step by step:\n"
                    "Step 1: Calculate the cost price. Both bought 3 cameras for $20 each. Cost = 3 * 20 = $60.\n"
                    "Step 2: Compute Maddox's profit. Maddox sold at $28 each. Total sales = 3 * 28 = $84. Maddox's profit = 84 - 60 = $24.\n"
                    "Step 3: Compute Theo's profit. Theo sold at $23 each. Total sales = 3 * 23 = $69. Theo's profit = 69 - 60 = $9.\n"
                    "Step 4: Subtract Theo's profit from Maddox's profit to find how much more Maddox got: 24 - 9 = $15.\n"
                    "The final profit difference is 15.\n"
                    "#### 15.0"
                )

        # Baker egg and flour problem
        elif "baker" in problem_text.lower() or "flour" in problem_text.lower():
            if "alternative" in prompt.lower():
                return (
                    "Alternative Method:\n"
                    "Let's represent the ratio of eggs to flour as a unit rate.\n"
                    "The recipe calls for 3 eggs per 2 cups of flour. This means the unit rate of eggs to flour is 3 / 2 = 1.5 eggs per cup of flour.\n"
                    "Since the baker has 6 cups of flour, we multiply the amount of flour by the unit rate of eggs:\n"
                    "Number of eggs = 6 cups * 1.5 eggs/cup = 9 eggs.\n"
                    "Thus, the baker needs 9 eggs.\n"
                    "#### 9.0"
                )
            elif "verification" in prompt.lower():
                return (
                    "Let's solve the proportion step by step:\n"
                    "Step 1: Write down the ratio of eggs to flour. Ratio = 3 eggs / 2 cups of flour.\n"
                    "Step 2: Set up a proportion. Let x be the number of eggs needed for 6 cups of flour.\n"
                    "3 / 2 = x / 6.\n"
                    "Step 3: Cross-multiply to solve for x:\n"
                    "2 * x = 3 * 6\n"
                    "2x = 18\n"
                    "x = 9 eggs.\n"
                    "Verification Step:\n"
                    "Let's verify by checking the ratio of eggs to flour with our answer: 9 eggs / 6 cups of flour = 1.5. The original ratio is 3 eggs / 2 cups of flour = 1.5. The ratios are equal, verifying our result.\n"
                    "#### 9.0"
                )
            else: # Standard CoT
                return (
                    "To find out how many eggs the baker needs, we can set up ratio steps:\n"
                    "Step 1: Identify the ratio: 3 eggs for every 2 cups of flour.\n"
                    "Step 2: The baker has 6 cups of flour. Since 6 cups is 3 times the amount in the recipe (6 / 2 = 3),\n"
                    "Step 3: We multiply the number of eggs required in the recipe by 3:\n"
                    "Eggs needed = 3 eggs * 3 = 9 eggs.\n"
                    "The baker will need 9 eggs.\n"
                    "#### 9.0"
                )

        # Sam book problem
        elif "cashier" in problem_text.lower() or "sam" in problem_text.lower():
            if "alternative" in prompt.lower():
                return (
                    "Let's work backwards from the $100 bill:\n"
                    "Start amount: $100.\n"
                    "Subtract cost of notebooks: sam bought 2 notebooks for $5 each. Total = $10. Remaining = $100 - $10 = $90.\n"
                    "Subtract cost of books: sam bought 4 books for $15 each. Total = $60. Remaining = $90 - $60 = $30.\n"
                    "The change he should receive is $30.\n"
                    "#### 30.0"
                )
            elif "verification" in prompt.lower():
                return (
                    "Step 1: Calculate total cost of books: 4 books * $15 = $60.\n"
                    "Step 2: Calculate total cost of notebooks: 2 notebooks * $5 = $10.\n"
                    "Step 3: Sum the costs to find total expenditure: $60 + $10 = $70.\n"
                    "Step 4: Subtract total expenditure from the paid bill: $100 - $70 = $30.\n"
                    "Verification Step:\n"
                    "Let's sum the change and total expenditure: $30 (change) + $70 (spent) = $100 (bill). The sum matches the paid amount.\n"
                    "#### 30.0"
                )
            else: # CoT
                return (
                    "Let's calculate the total cost first:\n"
                    "1. Cost of 4 books = 4 * 15 = $60.\n"
                    "2. Cost of 2 notebooks = 2 * 5 = $10.\n"
                    "3. Total Cost = 60 + 10 = $70.\n"
                    "4. Change received from $100 = 100 - 70 = $30.\n"
                    "He should receive $30 change.\n"
                    "#### 30.0"
                )

        # Default fallback solver (general)
        if "verification" in prompt.lower():
            return "General solution: Let's solve the math problem. The final value is 42. Verification check: 42 matches the check. #### 42"
        elif "alternative" in prompt.lower():
            return "Alternative method solution: An alternative way yields 42. #### 42"
        return "Standard CoT solution: Solving the problem. The answer is 42. #### 42"

class MultiViewGenerator:
    """Manages prompt engineering templates and coordinate multi-view generations."""
    def __init__(self, client: LLMClient):
        self.client = client
        self.templates = {
            "cot": (
                "Please solve the following math problem step by step. Explain your reasoning clearly. "
                "At the end of your response, output the final numerical answer after a '####' marker (e.g. '#### 42').\n\n"
                "Problem: {problem}"
            ),
            "verification": (
                "Please solve the following math problem step by step. Explain your reasoning clearly. "
                "Crucially, add a separate 'Verification' or 'Sanity Check' section at the end of your solution where you double-check your answer using a different logical path (e.g., checking constraints, working backwards, or double-counting). "
                "At the end of your response, output the final numerical answer after a '####' marker (e.g. '#### 42').\n\n"
                "Problem: {problem}"
            ),
            "alternative": (
                "Here is a math problem:\n{problem}\n\n"
                "Here is one way to solve it:\n{cot_response}\n\n"
                "Please solve this problem again, but use a GENUINELY DIFFERENT mathematical approach. "
                "For example, if the original solution solved equations directly, you could try working backwards from the numbers, grouping variables differently, using a visual/geometric reasoning description, or applying different mathematical operations. "
                "Explain your reasoning clearly, and at the end of your response, output the final numerical answer after a '####' marker (e.g. '#### 42')."
            )
        }

    def generate_views(self, problem: str) -> Dict[str, Dict[str, str]]:
        """Generates all 3 views (CoT, Verification, and Alternative) for a problem."""
        # 1. CoT Solution
        cot_prompt = self.templates["cot"].format(problem=problem)
        cot_response = self.client.generate(cot_prompt)

        # 2. Verification-Enforced Solution
        verif_prompt = self.templates["verification"].format(problem=problem)
        verif_response = self.client.generate(verif_prompt)

        # 3. Alternative Method Solution (takes CoT as context)
        alt_prompt = self.templates["alternative"].format(problem=problem, cot_response=cot_response)
        alt_response = self.client.generate(alt_prompt)

        return {
            "cot": {"prompt": cot_prompt, "response": cot_response},
            "verification": {"prompt": verif_prompt, "response": verif_response},
            "alternative": {"prompt": alt_prompt, "response": alt_response}
        }
