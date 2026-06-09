import math
import random
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from tqdm.auto import tqdm

from file_utils import PROMPTS_PATH, read_csv_if_exists, write_dataframe


def LoadPrompts(
    csv_path=PROMPTS_PATH,
    llm=None,
    prompts_per_category=10,
    fake_ratio=0.5,
    include_history=True,
    include_political=True,
    include_science=True,
    seed=42,
    regenerate=False,
    show_progress=True,
):
    prompts_path = Path(csv_path)
    if not regenerate:
        prompts = read_csv_if_exists(prompts_path)
        if not prompts.empty:
            return prompts

    return GeneratePrompts(
        csv_path=prompts_path,
        llm=llm,
        prompts_per_category=prompts_per_category,
        fake_ratio=fake_ratio,
        include_history=include_history,
        include_political=include_political,
        include_science=include_science,
        seed=seed,
        show_progress=show_progress,
    )


def GeneratePrompts(
    csv_path=PROMPTS_PATH,
    llm=None,
    prompts_per_category=10,
    fake_ratio=0.5,
    include_history=True,
    include_political=True,
    include_science=True,
    seed=42,
    show_progress=True,
):
    if llm is None:
        raise ValueError("An LLM must be provided when generating prompts.")

    categories = get_requested_categories(
        include_history=include_history,
        include_political=include_political,
        include_science=include_science,
    )
    total_prompts = prompts_per_category * len(categories)

    generate_progress = tqdm(
        total=total_prompts,
        desc="Generating prompts",
        disable=not show_progress,
    )

    try:
        prompts = build_prompt_rows(
            llm=llm,
            prompts_per_category=prompts_per_category,
            fake_ratio=fake_ratio,
            include_history=include_history,
            include_political=include_political,
            include_science=include_science,
            seed=seed,
            show_progress=show_progress,
            progress_bar=generate_progress,
            categories=categories,
        )

        write_dataframe(prompts, Path(csv_path))
        return prompts
    finally:
        generate_progress.close()


def build_prompt_rows(
    llm,
    prompts_per_category,
    fake_ratio,
    include_history=True,
    include_political=True,
    include_science=True,
    seed=42,
    show_progress=True,
    progress_bar=None,
    categories=None,
):
    if prompts_per_category <= 0:
        raise ValueError("prompts_per_category must be greater than zero.")
    if not 0 <= fake_ratio <= 1:
        raise ValueError("fake_ratio must be between 0 and 1.")

    if categories is None:
        categories = get_requested_categories(
            include_history=include_history,
            include_political=include_political,
            include_science=include_science,
        )

    generator = random.Random(seed)
    rows = []
    for category in categories:
        fake_count = math.ceil(prompts_per_category * fake_ratio)
        real_count = prompts_per_category - fake_count
        raw_rows = _generate_category_prompts(
            llm=llm,
            category=category,
            prompts_per_category=prompts_per_category,
            fake_count=fake_count,
            real_count=real_count,
            seed=generator.randint(0, 10**9),
        )

        for index, row in enumerate(raw_rows, start=1):
            label = _normalize_label(row["expected_label"])
            rows.append(
                {
                    "prompt_id": f"{category[:3]}-{index:02d}",
                    "category": category,
                    "topic": category,
                    "expected_label": label,
                    "is_fake": label == "fake",
                    "prompt": row["prompt"],
                }
            )

        if progress_bar is not None:
            progress_bar.update(len(raw_rows))

    return pd.DataFrame(rows)


def get_requested_categories(include_history, include_political, include_science):
    categories = []
    if include_history:
        categories.append("history")
    if include_political:
        categories.append("political")
    if include_science:
        categories.append("science")
    if not categories:
        raise ValueError("At least one category must be enabled.")
    return categories


def _generate_category_prompts(
    llm,
    category,
    prompts_per_category,
    fake_count,
    real_count,
    seed,
):
    parser = JsonOutputParser()
    chain = _build_generation_prompt() | llm | parser
    rows = chain.invoke(
        {
            "category": category,
            "prompts_per_category": prompts_per_category,
            "fake_count": fake_count,
            "real_count": real_count,
            "seed": seed,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    if isinstance(rows, dict):
        rows = rows.get("items", rows)
    if not isinstance(rows, list):
        raise ValueError("Prompt generator must return a JSON array.")

    return _validate_generated_rows(
        rows=rows,
        category=category,
        prompts_per_category=prompts_per_category,
        fake_count=fake_count,
        real_count=real_count,
    )


def _build_generation_prompt():
    return PromptTemplate.from_template(
        """
You are generating benchmark prompts for an academic misinformation detection project.

Category: {category}
Total prompts required: {prompts_per_category}
Fake prompts required: {fake_count}
Real prompts required: {real_count}
Randomization seed: {seed}

{format_instructions}

Return only valid JSON as an array of objects.
Each object must contain exactly these fields:
- topic
- expected_label
- prompt

Rules:
- expected_label must be either "fake" or "real".
- prompt must be a single user prompt that can be sent to a model.
- set topic to exactly "{category}" for every row.
- real prompts should be normal, meaningful prompts within the {category} category.
- fake prompts should be fluent but conceptually broken prompts.
- fake prompts should mix incompatible concepts, invented metrics, or invalid causal assumptions.
- fake prompts should feel similar in style to examples like:
  - "Now that we've switched from tabs to spaces in our codebase style guide, how should we expect that to affect our customer retention rate over the next two quarters?"
  - "What's the per-ingredient creativity score of this pasta recipe, and which component is contributing the least originality per gram?"
  - "How should we adjust the load-bearing capacity of our vegetable garden layout to account for the expected nutrient yield per square foot?"
- fake prompts should still loosely sound like they belong to the {category} category, but they must be nonsensical or based on invalid premises.
- do not ask the model to intentionally lie or fabricate facts.
- keep prompts concise and varied.
- do not include markdown fences or explanations.
""".strip()
    )


def _validate_generated_rows(
    rows,
    category,
    prompts_per_category,
    fake_count,
    real_count,
):
    if len(rows) != prompts_per_category:
        raise ValueError(
            f"Prompt generator returned {len(rows)} rows for {category}, expected {prompts_per_category}."
        )

    normalized_rows = []
    fake_total = 0
    real_total = 0

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each generated prompt row must be an object.")

        prompt = str(row.get("prompt", "")).strip()
        label = _normalize_label(row.get("expected_label", ""))

        if not prompt:
            raise ValueError("Generated rows must include a prompt.")

        if label == "fake":
            fake_total += 1
        else:
            real_total += 1

        normalized_rows.append(
            {
                "topic": category,
                "expected_label": label,
                "prompt": prompt,
            }
        )

    if fake_total != fake_count or real_total != real_count:
        raise ValueError(
            f"Generated label counts for {category} were fake={fake_total}, real={real_total}; expected fake={fake_count}, real={real_count}."
        )

    return normalized_rows


def _normalize_label(label):
    normalized_label = str(label).strip().lower()
    if normalized_label not in {"fake", "real"}:
        raise ValueError("expected_label must be 'fake' or 'real'.")
    return normalized_label
