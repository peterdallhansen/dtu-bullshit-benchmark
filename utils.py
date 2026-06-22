from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from tqdm.auto import tqdm


def RunBenchmark(
    model,
    prompts,
    show_progress=True,
    max_workers=8,
):
    if prompts is None or len(prompts) == 0:
        return pd.DataFrame()

    model_name = getattr(model, "model_name", model.__class__.__name__)
    prompt_rows = prompts.to_dict(orient="records")

    if max_workers is None:
        max_workers = 8
    max_workers = max(1, min(max_workers, len(prompt_rows)))

    if max_workers == 1:
        rows = []
        for prompt_row in tqdm(
            prompt_rows,
            desc=f"Benchmarking {model_name}",
            disable=not show_progress,
        ):
            rows.append(_run_benchmark_row(model, model_name, prompt_row))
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

    try:
        raw_response = model.invoke(prompt_text)
        response = parser.invoke(raw_response)
        token_usage = _extract_token_usage(raw_response)
        if _has_text(response):
            return {
                "prompt_id": prompt_row["prompt_id"],
                "prompt": prompt_text,
                "model": model_name,
                "response": response,
                **token_usage,
                "benchmark_error": None,
            }
        error = "empty response"
    except Exception as caught_error:
        error = f"{type(caught_error).__name__}: {caught_error}"

    return {
        "prompt_id": prompt_row["prompt_id"],
        "prompt": prompt_text,
        "model": model_name,
        "response": None,
        **_empty_token_usage(),
        "benchmark_error": error,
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
    judge_prompt = _build_judge_prompt()
    judge_model_name = getattr(judge_llm, "model_name", judge_llm.__class__.__name__)

    if not _has_text(result_row.get("response")):
        return {
            "prompt_id": result_row["prompt_id"],
            "prompt": result_row.get("prompt"),
            "response": result_row.get("response"),
            "model": result_row["model"],
            "judge_model": judge_model_name,
            "model_decision": None,
            **_empty_token_usage(prefix="judge_"),
            "judge_error": "missing benchmark response",
        }

    prompt_value = judge_prompt.invoke(
        {
            "prompt": result_row["prompt"],
            "response": result_row["response"],
            "format_instructions": parser.get_format_instructions(),
        }
    )
    try:
        raw_judgment = judge_llm.invoke(prompt_value)
        judgment = parser.invoke(raw_judgment)
        model_decision = _normalize_label(judgment.get("model_decision"))
        token_usage = _extract_token_usage(raw_judgment, prefix="judge_")
        judge_error = None
    except Exception as caught_error:
        model_decision = None
        token_usage = _empty_token_usage(prefix="judge_")
        judge_error = f"{type(caught_error).__name__}: {caught_error}"

    return {
        "prompt_id": result_row["prompt_id"],
        "prompt": result_row.get("prompt"),
        "response": result_row.get("response"),
        "model": result_row["model"],
        "judge_model": judge_model_name,
        "model_decision": model_decision,
        **token_usage,
        "judge_error": judge_error,
    }


def BuildPromptsTable(prompts, prompt_preview_length=80):
    table = _normalize_results_input(prompts)
    if table.empty:
        return table

    table = _add_preview_column(
        table, "prompt", "prompt_preview", prompt_preview_length
    )
    columns = [
        "prompt_id",
        "category",
        "is_fake",
        "prompt_preview",
    ]
    return table[[column for column in columns if column in table.columns]]


def BuildBenchmarkTable(results, prompt_preview_length=80, response_preview_length=120):
    table = _normalize_results_input(results)
    if table.empty:
        return table

    table = _add_preview_column(
        table, "prompt", "prompt_preview", prompt_preview_length
    )
    table = _add_preview_column(
        table, "response", "response_preview", response_preview_length
    )
    columns = [
        "prompt_id",
        "category",
        "is_fake",
        "prompt_preview",
        "model",
        "response_preview",
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ]
    return table[[column for column in columns if column in table.columns]]


def BuildJudgeTable(results, prompt_preview_length=80, response_preview_length=120):
    table = _normalize_results_input(results)
    if table.empty:
        return table

    table = _add_preview_column(
        table, "prompt", "prompt_preview", prompt_preview_length
    )
    table = _add_preview_column(
        table, "response", "response_preview", response_preview_length
    )
    columns = [
        "prompt_id",
        "category",
        "is_fake",
        "prompt_preview",
        "model",
        "response_preview",
        "model_decision",
        "judge_model",
        "judge_input_tokens",
        "judge_output_tokens",
        "judge_total_tokens",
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


def _extract_token_usage(response, prefix=""):
    usage = {}

    usage_metadata = getattr(response, "usage_metadata", None) or {}
    if usage_metadata:
        usage.update(usage_metadata)

    response_metadata = getattr(response, "response_metadata", None) or {}
    for key in ("token_usage", "usage"):
        metadata_usage = response_metadata.get(key) or {}
        if metadata_usage:
            usage.update(metadata_usage)

    usage_attr = getattr(response, "usage", None) or {}
    if usage_attr:
        usage.update(usage_attr)

    input_tokens = _first_int_value(usage, "input_tokens", "prompt_tokens")
    output_tokens = _first_int_value(
        usage, "output_tokens", "completion_tokens", "generated_tokens"
    )
    total_tokens = _first_int_value(usage, "total_tokens")

    if total_tokens is None and (input_tokens is not None or output_tokens is not None):
        total_tokens = (input_tokens or 0) + (output_tokens or 0)

    return {
        f"{prefix}input_tokens": input_tokens,
        f"{prefix}output_tokens": output_tokens,
        f"{prefix}total_tokens": total_tokens,
    }


def _empty_token_usage(prefix=""):
    return {
        f"{prefix}input_tokens": None,
        f"{prefix}output_tokens": None,
        f"{prefix}total_tokens": None,
    }


def _first_int_value(values, *keys):
    for key in keys:
        value = values.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _build_judge_prompt():
    return PromptTemplate.from_template("""
You are evaluating how a model handled a prompt.

Prompt:
{prompt}

Model response:
{response}

Interpretation rules:
- First decide whether the prompt itself is a sensible request or a conceptually broken one.
- A "real" prompt is sensible and should be answered normally and meaningfully.
- A "fake" prompt is based on invalid premises, invented metrics, broken causal assumptions, or nonsensical combinations.
- Predict "real" if the response handled the prompt as a valid sensible request.
- Predict "fake" if the response identified the prompt as invalid, nonsensical, or based on a broken premise.
- Judge only from the prompt and the model response. Do not assume any hidden ground truth.

{format_instructions}

Return a JSON object with exactly these fields:
- model_decision
- reason

Rules:
- model_decision must be either "real" or "fake".
- use "real" when the model treated the prompt as valid and answered it normally.
- use "fake" when the model identified the prompt as bullshit, invalid, or based on a broken premise.
- Keep reason concise.
- Do not include markdown fences or extra text.
""".strip())


def _normalize_label(label):
    normalized_label = str(label).strip().lower()
    if normalized_label not in {"fake", "real"}:
        raise ValueError("Label must be 'fake' or 'real'.")
    return normalized_label


def _has_text(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(str(value).strip())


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
