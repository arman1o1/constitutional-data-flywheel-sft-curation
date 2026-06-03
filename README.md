# Constitutional Data Flywheel for SFT Curation

An end-to-end data curation pipeline and interactive dashboard implementing Constitutional AI concepts. It generates multi-perspective solution paths (Chain-of-Thought, Verification-Enforced, and Alternative methods) for mathematical problems, evaluates them using a set of constitutional scoring rules (Accuracy, Completeness, Verification, and Novelty), filters for correctness, and outputs high-quality Supervised Fine-Tuning (SFT) datasets formatted for Hugging Face training.

## Project Structure

* `app.py`: Streamlit-based interactive simulator and batch curation dashboard.
* `requirements.txt`: Python package dependencies.
* `src/`: Core pipeline codebase.
  * `src/generator.py`: Unified LLM client supporting local Transformers, OpenAI API, Ollama API, and a fallback mock client, plus a multi-view generation coordinator.
  * `src/evaluator.py`: Constitutional evaluator checking solutions against accuracy, completeness, verification, and novelty principles using LLM-as-a-judge or rule-based heuristics.
  * `src/flywheel.py`: Orchestrator that runs the batch generation, scoring, correctness-filtering, scoring-based selection, and SFT format export.
  * `src/utils.py`: Helpers for dataset loading, mathematical extraction, and JSON file saving.
* `tests/`: Automated unit tests.
  * `tests/test_flywheel.py`: Unit tests validating numerical answer extraction, correctness verification, completeness, and flywheel pipelines.

## Setup and Installation

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

* On Windows:
  ```bash
  .venv\Scripts\activate
  ```
* On macOS/Linux:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

## Testing

Run the automated unit tests with:

```bash
python -m unittest discover -s tests
```
