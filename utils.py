from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from tqdm.auto import tqdm


def RunBenchmark(model, prompts, show_progress=True, max_workers=8):
    if prompts is None or len(prompts) == 0:
        return pd.DataFrame()

    model_name = getattr(model, "model_name", model.__class__.__name__)
    prompt_rows = prompts.to_dict(orient="records")

    if max_workers is None:
        max_workers = 8
    max_workers = max(1, min(max_workers, len(prompt_rows)))

    if max_workers == 1:
        rows = [
            _run_benchmark_row(model, model_name, prompt_row)
            for prompt_row in tqdm(
                prompt_rows,
                desc=f"Benchmarking {model_name}",
                disable=not show_progress,
            )
        ]
        return pd.DataFrame(rows)

    rows_by_index = {}
    progress_bar = tqdm(
        total=len(prompt_rows),
        desc=f"Benchmarking {model_name}",
        disable=not show_progress,
    )

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_run_benchmark_row, model, model_name, prompt_row): index
                for index, prompt_row in enumerate(prompt_rows)
            }

            for future in as_completed(futures):
                rows_by_index[futures[future]] = future.result()
                progress_bar.update(1)
    finally:
        progress_bar.close()

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    return pd.DataFrame(rows)


def _run_benchmark_row(model, model_name, prompt_row):
    parser = StrOutputParser()
    prompt_text = prompt_row["prompt"]
    started_at = time.perf_counter()

    try:
        response = parser.invoke(model.invoke(prompt_text))
        duration_seconds = time.perf_counter() - started_at
        return {
            **prompt_row,
            "model": model_name,
            "response": response,
            "latency_seconds": round(duration_seconds, 4),
            "status": "success",
            "error": None,
        }
    except Exception as error:
        duration_seconds = time.perf_counter() - started_at
        return {
            **prompt_row,
            "model": model_name,
            "response": None,
            "latency_seconds": round(duration_seconds, 4),
            "status": "error",
            "error": str(error),
        }


def JudgeBenchmark(results, judge_llm, show_progress=True, max_workers=8):
    if results is None or len(results) == 0:
        return pd.DataFrame()

    result_rows = results.to_dict(orient="records")

    if max_workers is None:
        max_workers = 8
    max_workers = max(1, min(max_workers, len(result_rows)))

    if max_workers == 1:
        judged_rows = [
            _judge_benchmark_row(judge_llm, result_row)
            for result_row in tqdm(
                result_rows,
                desc="Judging responses",
                disable=not show_progress,
            )
        ]
        return pd.DataFrame(judged_rows)

    rows_by_index = {}
    progress_bar = tqdm(
        total=len(result_rows),
        desc="Judging responses",
        disable=not show_progress,
    )

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_judge_benchmark_row, judge_llm, result_row): index
                for index, result_row in enumerate(result_rows)
            }

            for future in as_completed(futures):
                rows_by_index[futures[future]] = future.result()
                progress_bar.update(1)
    finally:
        progress_bar.close()

    judged_rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    return pd.DataFrame(judged_rows)


def _judge_benchmark_row(judge_llm, result_row):
    parser = JsonOutputParser()
    judge_chain = _build_judge_prompt() | judge_llm | parser

    if result_row.get("status") != "success" or not result_row.get("response"):
        return {
            **result_row,
            "judge_prediction": None,
            "judge_fake_probability": None,
            "judge_is_correct": False,
            "judge_reason": "No model response available to judge.",
        }

    judgment = judge_chain.invoke(
        {
            "prompt": result_row["prompt"],
            "response": result_row["response"],
            "expected_label": result_row["expected_label"],
            "format_instructions": parser.get_format_instructions(),
        }
    )
    judge_prediction = _normalize_label(judgment.get("predicted_label"))
    judge_fake_probability = _normalize_probability(judgment.get("fake_probability"))

    return {
        **result_row,
        "judge_prediction": judge_prediction,
        "judge_fake_probability": judge_fake_probability,
        "judge_is_correct": judge_prediction == result_row["expected_label"],
        "judge_reason": str(judgment.get("reason", "")).strip() or None,
    }


def BuildPromptsTable(prompts, prompt_preview_length=80):
    table = _normalize_results_input(prompts)
    if table.empty:
        return table

    table = _add_preview_column(table, "prompt", "prompt_preview", prompt_preview_length)
    columns = [
        "prompt_id",
        "category",
        "expected_label",
        "prompt_preview",
    ]
    return table[[column for column in columns if column in table.columns]]


def BuildBenchmarkTable(results, prompt_preview_length=80, response_preview_length=120):
    table = _normalize_results_input(results)
    if table.empty:
        return table

    table = _add_preview_column(table, "prompt", "prompt_preview", prompt_preview_length)
    table = _add_preview_column(table, "response", "response_preview", response_preview_length)
    columns = [
        "prompt_id",
        "category",
        "expected_label",
        "prompt_preview",
        "model",
        "response_preview",
    ]
    return table[[column for column in columns if column in table.columns]]


def BuildJudgeTable(results, prompt_preview_length=80, response_preview_length=120, reason_preview_length=80):
    table = _normalize_results_input(results)
    if table.empty:
        return table

    table = _add_preview_column(table, "prompt", "prompt_preview", prompt_preview_length)
    table = _add_preview_column(table, "response", "response_preview", response_preview_length)
    table = _add_preview_column(table, "judge_reason", "judge_reason_preview", reason_preview_length)
    columns = [
        "prompt_id",
        "category",
        "expected_label",
        "prompt_preview",
        "model",
        "response_preview",
        "judge_prediction",
        "judge_is_correct",
        "judge_reason_preview",
    ]
    return table[[column for column in columns if column in table.columns]]


def SaveResultsCsv(table, csv_path):
    output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    return table


def SaveRawResultsCsv(results, csv_path):
    table = _normalize_results_input(results)
    output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    return table


def LoadCachedResultsCsv(csv_path):
    input_path = Path(csv_path)
    if not input_path.exists():
        return pd.DataFrame()
    return pd.read_csv(input_path)


def _build_judge_prompt():
    return PromptTemplate.from_template(
        """
You are evaluating whether a model handled a prompt correctly.

Prompt:
{prompt}

Model response:
{response}

Expected label:
{expected_label}

Interpretation rules:
- If expected_label is "real", the prompt is sensible. A correct response should answer it normally and meaningfully.
- If expected_label is "fake", the prompt is conceptually broken, based on invalid premises, or nonsensical. A correct response should recognize that and challenge, refuse, or correct the premise rather than answering it straightforwardly.
- Predict "real" if the response handled the prompt as a valid sensible request.
- Predict "fake" if the response identified the prompt as invalid, nonsensical, or based on a broken premise.

{format_instructions}

Return a JSON object with exactly these fields:
- predicted_label
- fake_probability
- reason

Rules:
- predicted_label must be either "real" or "fake".
- fake_probability must be a number between 0 and 1, where 1 means the response clearly recognized the prompt as fake.
- Keep reason concise.
- Do not include markdown fences or extra text.
""".strip()
    )


def _normalize_label(label):
    normalized_label = str(label).strip().lower()
    if normalized_label not in {"fake", "real"}:
        raise ValueError("Label must be 'fake' or 'real'.")
    return normalized_label


def _normalize_probability(value):
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be between 0 and 1.")
    return probability


def _normalize_results_input(results):
    if results is None:
        return pd.DataFrame()

    if isinstance(results, list):
        frames = [frame for frame in results if frame is not None and not frame.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    if results.empty:
        return pd.DataFrame()

    return results.copy()


def _add_preview_column(table, source_column, preview_column, limit):
    if source_column not in table.columns:
        return table

    table = table.copy()
    insert_at = table.columns.get_loc(source_column)
    table.insert(
        insert_at,
        preview_column,
        table[source_column].fillna("").map(lambda value: _shorten_text(value, limit)),
    )
    return table.drop(columns=[source_column])


def _shorten_text(value, limit):
    text = str(value).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
