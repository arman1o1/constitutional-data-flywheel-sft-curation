# Constitutional Data Flywheel for SFT Curation

[![CI](https://github.com/arman1o1/constitutional-data-flywheel-sft-curation/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/constitutional-data-flywheel-sft-curation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

An end-to-end data curation pipeline and interactive dashboard implementing Constitutional AI concepts. It generates multi-perspective solution paths (Chain-of-Thought, Verification-Enforced, and Alternative methods) for math problems, evaluates them against four constitutional principles (Accuracy, Completeness, Verification, and Novelty), filters for mathematical correctness, and exports high-quality Supervised Fine-Tuning (SFT) datasets in chat JSONL format.

## Project Structure

```text
constitutional-data-flywheel-sft-curation/
├── .github/workflows/ci.yml              # Ruff lint/format + pytest matrix (Python 3.10-3.12)
├── app.py                                # Streamlit interactive simulator & batch dashboard
├── src/constitutional_flywheel/
│   ├── __init__.py                       # Public package exports
│   ├── cli.py                            # Headless batch curation CLI (flywheel-curate)
│   ├── evaluator.py                      # Constitutional scoring (Accuracy, Completeness, Verification, Novelty)
│   ├── flywheel.py                       # Batch orchestrator, correctness filter, top-N% selection & SFT export
│   ├── generator.py                      # Unified LLM client (mock, OpenAI, Ollama, Transformers) & MultiViewGenerator
│   ├── ui_styles.py                      # Streamlit CSS theme definitions
│   └── utils.py                          # Math answer extraction, dataset loading & JSON helpers
├── tests/                                # CPU-only pytest suite (zero external API/model calls)
├── LICENSE                               # MIT License
└── pyproject.toml                        # Package metadata, optional extras & CLI entrypoints
```

## Installation

The core curation pipeline, evaluator, and mock/HTTP backends have zero external runtime dependencies.

```bash
# Core package + dev/test tools
pip install -e ".[dev]"

# Interactive Streamlit dashboard
pip install -e ".[ui]"

# Local Hugging Face Transformers & GSM8K dataset support
pip install -e ".[llm]"
```

## Usage

### Headless Batch CLI

Run the curation flywheel directly from the terminal (supports `mock`, `openai`, `ollama`, and `transformers` backends):

```bash
flywheel-curate --backend mock --limit 5 --top-n-percent 0.8 --output-dir output
```

Set `FLYWHEEL_DATASET_PATH` or pass `--dataset-path path/to/problems.jsonl` to curate a custom JSONL dataset.

### Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

## Development & Testing

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
