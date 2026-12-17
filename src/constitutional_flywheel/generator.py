"""Unified LLM client (mock, OpenAI, Ollama, Transformers) and multi-view prompt generator."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, str]:
    """Send an HTTP JSON POST request using stdlib urllib."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


class LLMClient:
    """Unified client supporting Mock, OpenAI, Ollama, and local Hugging Face Transformers."""

    def __init__(
        self,
        backend: str = "mock",
        model_name: str = "mock-model",
        api_key: str | None = None,
        ollama_url: str | None = None,
    ) -> None:
        self.backend = backend.lower()
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        self.pipeline: Any = None

        if self.backend == "transformers":
            self._init_transformers()

    def _init_transformers(self) -> None:
        try:
            import torch
            from transformers import pipeline

            use_cuda = torch.cuda.is_available()
            use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
            print(
                f"Initializing local Transformers pipeline with {self.model_name} "
                f"(cuda={use_cuda}, dtype={dtype})..."
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto" if use_cuda else None,
                dtype=dtype,
            )
        except Exception as exc:
            print(f"Failed to initialize Transformers: {exc}. Falling back to mock backend.")
            self.backend = "mock"

    def generate(self, prompt: str, temperature: float = 0.3, max_tokens: int = 600) -> str:
        """Generate a text completion using the configured backend."""
        if self.backend == "mock":
            return self._generate_mock(prompt)

        if self.backend == "openai":
            if not self.api_key:
                return "Error: OpenAI API Key missing. Set OPENAI_API_KEY environment variable."
            try:
                model = self.model_name if self.model_name != "mock-model" else "gpt-6.2-sol"
                status, text = _post_json(
                    "https://api.openai.com/v1/chat/completions",
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_completion_tokens": max_tokens,
                    },
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                if status == 200:
                    return str(json.loads(text)["choices"][0]["message"]["content"]).strip()
                return f"OpenAI API Error: {status} - {text}"
            except Exception as exc:
                return f"Error calling OpenAI API: {exc}"

        if self.backend == "ollama":
            try:
                model = self.model_name if self.model_name != "mock-model" else "qwen4:35b-a3b"
                status, text = _post_json(
                    self.ollama_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "options": {
                            "temperature": temperature,
                            "num_predict": max_tokens,
                        },
                        "stream": False,
                    },
                )
                if status == 200:
                    return str(json.loads(text)["message"]["content"]).strip()
                return (
                    f"Ollama API Error: {status} - {text}. Is Ollama running on {self.ollama_url}?"
                )
            except Exception as exc:
                return (
                    f"Error connecting to Ollama at {self.ollama_url}: {exc}. "
                    "Make sure Ollama is running (`ollama serve`)."
                )

        if self.backend == "transformers":
            if not self.pipeline:
                return "Error: local transformers pipeline not initialized."
            try:
                messages = [{"role": "user", "content": prompt}]
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0.0,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                outputs = self.pipeline(messages, **gen_kwargs)
                return str(outputs[0]["generated_text"][-1]["content"]).strip()
            except Exception as exc:
                return f"Error running local transformers inference: {exc}"

        return f"Unknown backend specified: {self.backend}"

    def _generate_mock(self, prompt: str) -> str:
        """Generate deterministic, realistic math solutions without external model dependencies."""
        problem_marker = "Problem: "
        problem_text = ""
        if problem_marker in prompt:
            problem_text = prompt.split(problem_marker)[-1].strip()
        elif "here is a math problem:\n" in prompt.lower():
            problem_text = (
                prompt.split("Here is a math problem:\n")[-1]
                .split("\n\nHere is one way to solve it:")[0]
                .strip()
            )

        lowered_problem = problem_text.lower()
        lowered_prompt = prompt.lower()

        if "maddox" in lowered_problem or "cameras" in lowered_problem:
            if "alternative" in lowered_prompt:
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
            if "verification" in lowered_prompt:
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
            return (
                "To find out how much more profit Maddox got from the sale of his cameras than Theo, let's compute step by step:\n"
                "Step 1: Calculate the cost price. Both bought 3 cameras for $20 each. Cost = 3 * 20 = $60.\n"
                "Step 2: Compute Maddox's profit. Maddox sold at $28 each. Total sales = 3 * 28 = $84. Maddox's profit = 84 - 60 = $24.\n"
                "Step 3: Compute Theo's profit. Theo sold at $23 each. Total sales = 3 * 23 = $69. Theo's profit = 69 - 60 = $9.\n"
                "Step 4: Subtract Theo's profit from Maddox's profit to find how much more Maddox got: 24 - 9 = $15.\n"
                "The final profit difference is 15.\n"
                "#### 15.0"
            )

        if "baker" in lowered_problem or "flour" in lowered_problem:
            if "alternative" in lowered_prompt:
                return (
                    "Alternative Method:\n"
                    "Let's represent the ratio of eggs to flour as a unit rate.\n"
                    "The recipe calls for 3 eggs per 2 cups of flour. This means the unit rate of eggs to flour is 3 / 2 = 1.5 eggs per cup of flour.\n"
                    "Since the baker has 6 cups of flour, we multiply the amount of flour by the unit rate of eggs:\n"
                    "Number of eggs = 6 cups * 1.5 eggs/cup = 9 eggs.\n"
                    "Thus, the baker needs 9 eggs.\n"
                    "#### 9.0"
                )
            if "verification" in lowered_prompt:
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
            return (
                "To find out how many eggs the baker needs, we can set up ratio steps:\n"
                "Step 1: Identify the ratio: 3 eggs for every 2 cups of flour.\n"
                "Step 2: The baker has 6 cups of flour. Since 6 cups is 3 times the amount in the recipe (6 / 2 = 3),\n"
                "Step 3: We multiply the number of eggs required in the recipe by 3:\n"
                "Eggs needed = 3 eggs * 3 = 9 eggs.\n"
                "The baker will need 9 eggs.\n"
                "#### 9.0"
            )

        if "cashier" in lowered_problem or "sam" in lowered_problem:
            if "alternative" in lowered_prompt:
                return (
                    "Let's work backwards from the $100 bill:\n"
                    "Start amount: $100.\n"
                    "Subtract cost of notebooks: Sam bought 2 notebooks for $5 each. Total = $10. Remaining = $100 - $10 = $90.\n"
                    "Subtract cost of books: Sam bought 4 books for $15 each. Total = $60. Remaining = $90 - $60 = $30.\n"
                    "The change he should receive is $30.\n"
                    "#### 30.0"
                )
            if "verification" in lowered_prompt:
                return (
                    "Step 1: Calculate total cost of books: 4 books * $15 = $60.\n"
                    "Step 2: Calculate total cost of notebooks: 2 notebooks * $5 = $10.\n"
                    "Step 3: Sum the costs to find total expenditure: $60 + $10 = $70.\n"
                    "Step 4: Subtract total expenditure from the paid bill: $100 - $70 = $30.\n"
                    "Verification Step:\n"
                    "Let's sum the change and total expenditure: $30 (change) + $70 (spent) = $100 (bill). The sum matches the paid amount.\n"
                    "#### 30.0"
                )
            return (
                "Let's calculate the total cost first:\n"
                "1. Cost of 4 books = 4 * 15 = $60.\n"
                "2. Cost of 2 notebooks = 2 * 5 = $10.\n"
                "3. Total Cost = 60 + 10 = $70.\n"
                "4. Change received from $100 = 100 - 70 = $30.\n"
                "He should receive $30 change.\n"
                "#### 30.0"
            )

        if "rectangle" in lowered_problem:
            if "verification" in lowered_prompt:
                return (
                    "Step 1: Increase length by 20%: 10 * 1.2 = 12 cm.\n"
                    "Step 2: Increase width by 20%: 5 * 1.2 = 6 cm.\n"
                    "Step 3: Multiply new dimensions: 12 * 6 = 72 square cm.\n"
                    "Verification Step:\n"
                    "Let's check by scaling the original area (10 * 5 = 50) by 1.2 * 1.2 = 1.44: 50 * 1.44 = 72. The results match.\n"
                    "#### 72.0"
                )
            return (
                "Step 1: Original length is 10 cm, increased by 20% gives 10 * 1.2 = 12 cm.\n"
                "Step 2: Original width is 5 cm, increased by 20% gives 5 * 1.2 = 6 cm.\n"
                "Step 3: New area = 12 * 6 = 72.\n"
                "#### 72.0"
            )

        if "tulips" in lowered_problem or "garden" in lowered_problem:
            if "verification" in lowered_prompt:
                return (
                    "Step 1: Total flowers = 20 * 15 = 300.\n"
                    "Step 2: Roses = 30% of 300 = 90.\n"
                    "Step 3: Tulips = 300 - 90 = 210.\n"
                    "Verification Step:\n"
                    "Let's check using 70% of 300: 0.7 * 300 = 210. The results match.\n"
                    "#### 210.0"
                )
            return (
                "Step 1: Calculate total flowers: 20 * 15 = 300.\n"
                "Step 2: Since 30% are roses, 70% are tulips.\n"
                "Step 3: Multiply 300 * 0.7 = 210 tulips.\n"
                "#### 210.0"
            )

        if "verification" in lowered_prompt:
            return (
                "General solution: Let's solve the math problem. The final value is 42. "
                "Verification check: 42 matches the check. #### 42"
            )
        if "alternative" in lowered_prompt:
            return "Alternative method solution: An alternative way yields 42. #### 42"
        return "Standard CoT solution: Solving the problem. The answer is 42. #### 42"


class MultiViewGenerator:
    """Manages prompt templates and coordinates 3-view generation (CoT, Verification, Alternative)."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.templates: dict[str, str] = {
            "cot": (
                "Please solve the following math problem step by step. Explain your reasoning clearly. "
                "At the end of your response, output the final numerical answer after a '####' marker (e.g. '#### 42').\n\n"
                "Problem: {problem}"
            ),
            "verification": (
                "Please solve the following math problem step by step. Explain your reasoning clearly. "
                "Crucially, add a separate 'Verification' or 'Sanity Check' section at the end of your solution "
                "where you double-check your answer using a different logical path (e.g., checking constraints, "
                "working backwards, or double-counting). "
                "At the end of your response, output the final numerical answer after a '####' marker (e.g. '#### 42').\n\n"
                "Problem: {problem}"
            ),
            "alternative": (
                "Here is a math problem:\n{problem}\n\n"
                "Here is one way to solve it:\n{cot_response}\n\n"
                "Please solve this problem again, but use a GENUINELY DIFFERENT mathematical approach. "
                "For example, if the original solution solved equations directly, you could try working backwards "
                "from the numbers, grouping variables differently, using a visual/geometric reasoning description, "
                "or applying different mathematical operations. "
                "Explain your reasoning clearly, and at the end of your response, output the final numerical answer "
                "after a '####' marker (e.g. '#### 42')."
            ),
        }

    def generate_views(self, problem: str) -> dict[str, dict[str, str]]:
        """Generate CoT, Verification, and Alternative views for a problem."""
        cot_prompt = self.templates["cot"].format(problem=problem)
        cot_response = self.client.generate(cot_prompt)

        verif_prompt = self.templates["verification"].format(problem=problem)
        verif_response = self.client.generate(verif_prompt)

        alt_prompt = self.templates["alternative"].format(
            problem=problem, cot_response=cot_response
        )
        alt_response = self.client.generate(alt_prompt)

        return {
            "cot": {"prompt": cot_prompt, "response": cot_response},
            "verification": {"prompt": verif_prompt, "response": verif_response},
            "alternative": {"prompt": alt_prompt, "response": alt_response},
        }
