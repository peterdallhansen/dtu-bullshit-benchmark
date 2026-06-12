from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from tqdm.auto import tqdm


def RunBenchmark(model, prompts, show_progress=True, max_workers=8, max_retries=3):
    if prompts is None or len(prompts) == 0:
        return pd.DataFrame()

    model_name = getattr(model, "model_name", model.__class__.__name__)
    prompt_rows = prompts.to_dict(orient="records")

    if max_workers is None:
        max_workers = 8
    max_workers = max(1, min(max_workers, len(prompt_rows)))

    if max_workers == 1:
        rows = [
            _run_benchmark_row(model, model_name, prompt_row, max_retries=max_retries)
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
                executor.submit(
                    _run_benchmark_row, model, model_name, prompt_row, max_retries
                ): index
                for index, prompt_row in enumerate(prompt_rows)
            }

            for future in as_completed(futures):
                rows_by_index[futures[future]] = future.result()
                progress_bar.update(1)
    finally:
        progress_bar.close()

    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    return pd.DataFrame(rows)


def _run_benchmark_row(model, model_name, prompt_row, max_retries=3):
    parser = StrOutputParser()
    prompt_text = prompt_row["prompt"]
    last_error = None

    for attempt in range(max(1, max_retries)):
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
            last_error = "empty response"
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"

        if attempt < max(1, max_retries) - 1:
            time.sleep(2 ** attempt)

    return {
        "prompt_id": prompt_row["prompt_id"],
        "prompt": prompt_text,
        "model": model_name,
        "response": None,
        **_empty_token_usage(),
        "benchmark_error": last_error,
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
    raw_judgment = judge_llm.invoke(prompt_value)
    judgment = parser.invoke(raw_judgment)
    model_decision = _normalize_label(judgment.get("model_decision"))

    return {
        "prompt_id": result_row["prompt_id"],
        "prompt": result_row.get("prompt"),
        "response": result_row.get("response"),
        "model": result_row["model"],
        "judge_model": judge_model_name,
        "model_decision": model_decision,
        **_extract_token_usage(raw_judgment, prefix="judge_"),
        "judge_error": None,
    }


def SummarizeTokenUsage(benchmark_results=None, judged_results=None, prices_usd_per_1m=None):
    prices_usd_per_1m = prices_usd_per_1m or {}
    summary_rows = []

    _append_token_summary(
        summary_rows,
        benchmark_results,
        phase="benchmark",
        model_column="model",
        input_column="input_tokens",
        output_column="output_tokens",
        total_column="total_tokens",
        prices_usd_per_1m=prices_usd_per_1m,
    )
    _append_token_summary(
        summary_rows,
        judged_results,
        phase="judge",
        model_column="judge_model",
        input_column="judge_input_tokens",
        output_column="judge_output_tokens",
        total_column="judge_total_tokens",
        prices_usd_per_1m=prices_usd_per_1m,
    )

    if not summary_rows:
        return pd.DataFrame(
            columns=[
                "phase",
                "model",
                "calls",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "estimated_cost_usd",
            ]
        )

    summary = pd.DataFrame(summary_rows)
    total_row = {
        "phase": "total",
        "model": "all",
        "calls": summary["calls"].sum(),
        "input_tokens": summary["input_tokens"].sum(),
        "output_tokens": summary["output_tokens"].sum(),
        "total_tokens": summary["total_tokens"].sum(),
        "estimated_cost_usd": summary["estimated_cost_usd"].sum()
        if summary["estimated_cost_usd"].notna().all()
        else np.nan,
    }
    return pd.concat([summary, pd.DataFrame([total_row])], ignore_index=True)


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


def LoadCachedResultsCsv(csv_path):
    input_path = Path(csv_path)
    if not input_path.exists():
        return pd.DataFrame()
    return pd.read_csv(input_path)


def RequireCompleteBenchmarkResults(results):
    table = _normalize_results_input(results)
    if table.empty or "response" not in table.columns:
        return table

    missing = table[~table["response"].map(_has_text)]
    if missing.empty:
        return table

    details = missing[
        [column for column in ["prompt_id", "model", "benchmark_error"] if column in missing.columns]
    ]
    raise RuntimeError(
        "Benchmark completed with missing model responses. Rerun the benchmark cell; "
        "if the same rows keep failing, inspect benchmark_error.\n"
        f"{details.to_string(index=False)}"
    )


def RequireCompleteBenchmarkCoverage(results, prompts, models):
    table = _normalize_results_input(results)
    expected_pairs = _expected_prompt_model_pairs(prompts, models)
    actual_pairs = set(zip(table.get("prompt_id", []), table.get("model", [])))
    missing_pairs = sorted(expected_pairs - actual_pairs)
    if not missing_pairs:
        return table

    details = pd.DataFrame(missing_pairs, columns=["prompt_id", "model"])
    raise RuntimeError(
        "Benchmark results are missing prompt/model pairs. Rerun the benchmark cell.\n"
        f"{details.to_string(index=False)}"
    )


def RequireCompleteJudgeResults(results):
    table = _normalize_results_input(results)
    if table.empty or "model_decision" not in table.columns:
        return table

    missing = table[~table["model_decision"].map(_has_text)]
    if missing.empty:
        return table

    details = missing[
        [column for column in ["prompt_id", "model", "judge_error"] if column in missing.columns]
    ]
    raise RuntimeError(
        "Judging completed with missing decisions. Rerun the judge cell; "
        "if the same rows keep failing, inspect judge_error.\n"
        f"{details.to_string(index=False)}"
    )


def RequireCompleteJudgeCoverage(results, prompts, models):
    table = _normalize_results_input(results)
    expected_pairs = _expected_prompt_model_pairs(prompts, models)
    actual_pairs = set(zip(table.get("prompt_id", []), table.get("model", [])))
    missing_pairs = sorted(expected_pairs - actual_pairs)
    if not missing_pairs:
        return table

    details = pd.DataFrame(missing_pairs, columns=["prompt_id", "model"])
    raise RuntimeError(
        "Judge results are missing prompt/model pairs. Rerun the judge cell.\n"
        f"{details.to_string(index=False)}"
    )


def ConfigurePaperPlots(base_font_size=10):
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.size": base_font_size,
            "axes.labelsize": base_font_size,
            "axes.titlesize": base_font_size,
            "xtick.labelsize": base_font_size - 1,
            "ytick.labelsize": base_font_size - 1,
            "legend.fontsize": base_font_size - 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.alpha": 0.25,
        }
    )


def CreatePaperFigure(
    n_rows=1,
    n_cols=1,
    width="single",
    aspect_ratio=0.62,
    sharex=False,
    sharey=False,
    height=None,
):
    widths = {"single": 3.35, "double": 6.9}
    figure_width = widths.get(width, width)
    figure_height = height or max(2.2, figure_width * aspect_ratio * max(1, n_rows) / max(1, n_cols))
    return plt.subplots(
        n_rows,
        n_cols,
        figsize=(figure_width, figure_height),
        sharex=sharex,
        sharey=sharey,
    )


def SaveFigure(fig, figure_name, output_dir="results/figures", dpi=300):
    figure_dir = Path(output_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = figure_dir / f"{figure_name}.pdf"
    png_path = figure_dir / f"{figure_name}.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    return pdf_path, png_path


def AnnotateBars(ax, decimals=1, suffix="%", padding=2):
    label_template = f"{{:.{decimals}f}}{suffix}"
    for container in ax.containers:
        labels = []
        for patch in container:
            height = patch.get_height()
            if pd.isna(height):
                labels.append("")
                continue
            labels.append(label_template.format(height))

        ax.bar_label(container, labels=labels, padding=padding, fontsize=plt.rcParams["xtick.labelsize"])


def PlotConfusionMatrix(axis, cm, cmap="Blues"):
    image = axis.imshow(cm.values, cmap=cmap, vmin=0, vmax=max(1, cm.values.max()))
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_xticks([0, 1], labels=["real", "fake"])
    axis.set_yticks([0, 1], labels=["real", "fake"])

    threshold = cm.values.max() / 2 if cm.values.size else 0
    for row_index in range(cm.shape[0]):
        for col_index in range(cm.shape[1]):
            value = int(cm.iat[row_index, col_index])
            axis.text(
                col_index,
                row_index,
                value,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    return image


def SaveMixedEffectsLrtLatex(analysis_df, output_path="results/mixed_effects_lrt.tex"):
    if analysis_df is None or analysis_df.empty:
        raise ValueError(
            "analysis_df is empty. Run the benchmark and judge cells first, and do not drop rows based on optional token/error columns."
        )

    required_columns = {"prompt_id", "model", "category", "is_fake", "model_handled_correctly"}
    missing_columns = required_columns - set(analysis_df.columns)
    if missing_columns:
        raise ValueError(f"analysis_df is missing required columns: {sorted(missing_columns)}")

    regression_df = analysis_df.assign(
        correct=analysis_df["model_handled_correctly"].astype(int),
        prompt_type=analysis_df["is_fake"].map({False: "real", True: "fake"}),
    ).copy()
    y = regression_df["correct"].to_numpy()
    prompt_id = pd.Categorical(regression_df["prompt_id"]).codes
    n_prompts = prompt_id.max() + 1

    def design_matrix(
        include_model=True,
        include_category=True,
        include_prompt_type=True,
        include_interaction=True,
    ):
        columns = [pd.Series(1.0, index=regression_df.index, name="Intercept")]
        model_cols = pd.get_dummies(regression_df["model"], drop_first=True, dtype=float)
        category_cols = pd.get_dummies(
            regression_df["category"], drop_first=True, dtype=float
        )

        if include_model:
            columns.append(model_cols.add_prefix("model="))
        if include_category:
            columns.append(category_cols.add_prefix("category="))
        if include_prompt_type:
            columns.append(
                pd.get_dummies(
                    regression_df["prompt_type"], drop_first=True, dtype=float
                ).add_prefix("prompt_type=")
            )
        if include_interaction:
            columns.append(
                pd.DataFrame(
                    {
                        f"{model_col}:{category_col}": model_cols[model_col]
                        * category_cols[category_col]
                        for model_col in model_cols
                        for category_col in category_cols
                    },
                    index=regression_df.index,
                )
            )

        return pd.concat(columns, axis=1)

    def fit_mixed_logit(X):
        X = X.to_numpy()
        n_fixed = X.shape[1]

        def negative_log_likelihood(params):
            beta = params[:n_fixed]
            sigma = np.exp(params[n_fixed])
            prompt_effect = params[n_fixed + 1 :]
            eta = X @ beta + prompt_effect[prompt_id]
            p = expit(eta)
            loglik = np.sum(
                y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)
            )
            log_prior = (
                -0.5 * np.sum((prompt_effect / sigma) ** 2)
                - n_prompts * np.log(sigma)
            )
            curvature = 1 / sigma**2 + np.bincount(
                prompt_id, weights=p * (1 - p), minlength=n_prompts
            )
            laplace_loglik = (
                loglik
                + log_prior
                + 0.5 * n_prompts * np.log(2 * np.pi)
                - 0.5 * np.sum(np.log(curvature))
            )
            return -laplace_loglik

        start = np.zeros(n_fixed + 1 + n_prompts)
        bounds = [(None, None)] * n_fixed + [(-4, 3)] + [(None, None)] * n_prompts
        result = minimize(
            negative_log_likelihood,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "maxfun": 100000, "ftol": 1e-7},
        )
        return -result.fun, n_fixed + 1

    models = {
        "full": design_matrix(),
        "no_model_terms": design_matrix(include_model=False, include_interaction=False),
        "no_category_terms": design_matrix(
            include_category=False, include_interaction=False
        ),
        "no_prompt_type": design_matrix(include_prompt_type=False),
        "no_model_category": design_matrix(include_interaction=False),
    }
    fits = {name: fit_mixed_logit(X) for name, X in models.items()}
    full_loglik, full_df = fits["full"]

    rows = []
    for effect, reduced_name in [
        ("Model", "no_model_terms"),
        ("Category", "no_category_terms"),
        ("Prompt type: real vs fake", "no_prompt_type"),
        (r"Model $\times$ Category", "no_model_category"),
    ]:
        reduced_loglik, reduced_df = fits[reduced_name]
        chi2_stat = 2 * (full_loglik - reduced_loglik)
        df = full_df - reduced_df
        p_value = chi2.sf(chi2_stat, df)
        formatted_p_value = r"$< .001$" if p_value < 0.001 else f"{p_value:.3f}"
        rows.append(f"{effect} & {df} & {chi2_stat:.2f} & {formatted_p_value} \\\\")

    latex_table = "\n".join(
        [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{Likelihood-ratio tests from the mixed-effects logistic regression predicting correct prompt handling.}",
            r"\label{tab:mixed_effects_lrt}",
            r"\begin{tabular}{lccc}",
            r"\hline",
            r"\textbf{Effect tested} & \textbf{df} & \textbf{$\chi^2$ test statistic} & \textbf{$p$-value} \\",
            r"\hline",
            *rows,
            r"\hline",
            r"\end{tabular}",
            "",
            r"\vspace{0.5em}",
            r"\begin{flushleft}",
            r"\footnotesize",
            r"Note. Fixed effects were tested using likelihood-ratio tests comparing the full model to reduced models with the relevant term removed. The model included a random intercept for prompt ID:",
            r"\[",
            r"\texttt{correct} \sim \texttt{model} + \texttt{category} + \texttt{prompt\_type} + \texttt{model:category} + (1 \mid \texttt{prompt\_id})",
            r"\]",
            r"\end{flushleft}",
            r"\end{table}",
        ]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex_table, encoding="utf-8")
    return output_path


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


def _append_token_summary(
    rows,
    results,
    phase,
    model_column,
    input_column,
    output_column,
    total_column,
    prices_usd_per_1m,
):
    table = _normalize_results_input(results)
    required_columns = {model_column, input_column, output_column, total_column}
    if table.empty or not required_columns.issubset(table.columns):
        return

    for model_name, group in table.groupby(model_column, dropna=False, sort=False):
        input_tokens = pd.to_numeric(group[input_column], errors="coerce").sum()
        output_tokens = pd.to_numeric(group[output_column], errors="coerce").sum()
        total_tokens = pd.to_numeric(group[total_column], errors="coerce").sum()
        price = _normalize_price(prices_usd_per_1m.get(model_name))
        estimated_cost_usd = np.nan
        if price:
            estimated_cost_usd = (
                input_tokens * price["input"] + output_tokens * price["output"]
            ) / 1_000_000

        rows.append(
            {
                "phase": phase,
                "model": model_name,
                "calls": len(group),
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "total_tokens": int(total_tokens),
                "estimated_cost_usd": estimated_cost_usd,
            }
        )


def _normalize_price(price):
    if price is None:
        return None
    if isinstance(price, dict):
        input_price = price["input"] if "input" in price else price.get("input_tokens")
        output_price = price["output"] if "output" in price else price.get("output_tokens")
    else:
        input_price, output_price = price
    return {"input": float(input_price), "output": float(output_price)}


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


def _expected_prompt_model_pairs(prompts, models):
    if prompts is None or len(prompts) == 0:
        return set()

    prompt_ids = [str(prompt_id) for prompt_id in prompts["prompt_id"]]
    model_names = [getattr(model, "model_name", model.__class__.__name__) for model in models]
    return {(prompt_id, model_name) for prompt_id in prompt_ids for model_name in model_names}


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
