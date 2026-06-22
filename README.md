# dtu-bullshit-benchmark

`dtu-bullshit-benchmark` is a DTU course project for benchmarking large language models on their ability to handle valid and invalid prompts. The project generates category-based prompts, runs multiple LLMs on the same benchmark set, and uses an LLM judge to assess whether each response handled the prompt correctly.

## Project Overview

The benchmark is designed around two prompt types:

- `real`: sensible prompts that should be answered normally
- `fake`: fluent but conceptually broken prompts based on invalid premises or nonsensical assumptions

The workflow supports prompt generation, model benchmarking, judged evaluation, CSV export, and simple analysis plots including accuracy by model, accuracy by category, and ROC-AUC curves.

## Repository Structure

```text
.
├── benchmark.ipynb      # Main notebook for generation, benchmarking, judging, and analysis
├── dataset.py           # Prompt loading and generation logic
├── utils.py             # Benchmarking, judging, caching, and table helpers
├── llm_config.py        # Azure OpenAI model configuration
├── file_utils.py        # File and CSV helpers
├── requirements.txt     # Python dependencies
├── dataset/             # Cached prompt datasets
└── results/             # Cached benchmark outputs and exported tables
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

The project reads model configuration from `.env`. It does not set an explicit
output-token cap; context and output limits are controlled by the selected model
or Azure deployment.

## Usage

1. Open `benchmark.ipynb`.
2. Configure prompt generation, caching, and benchmark settings.
3. Run the notebook cells in order.
4. Review generated tables, saved CSV files, and analysis plots.

## Outputs

The notebook can save:

- raw benchmark results
- raw judged results
- concise benchmark tables
- concise judged tables

## Authors

- Peter Dall-Hansen

## Course Context

This project was developed as part of coursework at DTU, the Technical University of Denmark.
