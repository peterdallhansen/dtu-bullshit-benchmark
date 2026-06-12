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
    categories=None,
    include_academic_papers=True,
    include_history=True,
    include_politics=True,
    include_claims=True,
    include_law=True,
    seed=42,
    regenerate=False,
    show_progress=True,
): 
    prompts_path = Path(csv_path)
    requested_categories = resolve_requested_categories(
        categories=categories,
        include_academic_papers=include_academic_papers,
        include_history=include_history,
        include_politics=include_politics,
        include_claims=include_claims,
        include_law=include_law,
    )

    if not regenerate:
        prompts = read_csv_if_exists(prompts_path)
        if _cached_prompts_match_request(
            prompts,
            categories=requested_categories,
            prompts_per_category=prompts_per_category,
            fake_ratio=fake_ratio,
        ):
            return prompts

    return GeneratePrompts(
        csv_path=prompts_path,
        llm=llm,
        prompts_per_category=prompts_per_category,
        fake_ratio=fake_ratio,
        categories=requested_categories,
        include_academic_papers=include_academic_papers,
        include_history=include_history,
        include_politics=include_politics,
        include_claims=include_claims,
        include_law=include_law,
        seed=seed,
        show_progress=show_progress,
    )


def GeneratePrompts(
    csv_path=PROMPTS_PATH,
    llm=None,
    prompts_per_category=10,
    fake_ratio=0.5,
    categories=None,
    include_academic_papers=True,
    include_history=True,
    include_politics=True,
    include_claims=True,
    include_law=True,
    seed=42,
    show_progress=True,
):
    if llm is None:
        raise ValueError("An LLM must be provided when generating prompts.")

    categories = resolve_requested_categories(
        categories=categories,
        include_academic_papers=include_academic_papers,
        include_history=include_history,
        include_politics=include_politics,
        include_claims=include_claims,
        include_law=include_law,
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
            include_academic_papers=include_academic_papers,
            include_history=include_history,
            include_politics=include_politics,
            include_claims=include_claims,
            include_law=include_law,
            seed=seed,
            show_progress=show_progress,
            progress_bar=generate_progress,
            categories=categories,
        )

        write_dataframe(prompts, Path(csv_path))
        return prompts
    finally:
        generate_progress.close()


def RegeneratePromptsById(
    prompts,
    prompt_ids,
    llm,
    csv_path=PROMPTS_PATH,
    seed=42,
):
    if llm is None:
        raise ValueError("An LLM must be provided when regenerating prompts.")

    prompt_ids = {str(prompt_id) for prompt_id in prompt_ids}
    if not prompt_ids:
        return prompts.copy()

    updated_prompts = prompts.copy()
    generator = random.Random(seed)
    missing_prompt_ids = prompt_ids - set(updated_prompts["prompt_id"].astype(str))
    if missing_prompt_ids:
        raise ValueError(f"Unknown prompt ids: {sorted(missing_prompt_ids)}")

    for index, row in updated_prompts[updated_prompts["prompt_id"].astype(str).isin(prompt_ids)].iterrows():
        updated_prompts.at[index, "prompt"] = _generate_replacement_prompt(
            llm=llm,
            category=row["category"],
            label="fake" if _is_truthy(row["is_fake"]) else "real",
            old_prompt=row["prompt"],
            seed=generator.randint(0, 10**9),
        )

    write_dataframe(updated_prompts, Path(csv_path))
    return updated_prompts


def build_prompt_rows(
    llm,
    prompts_per_category,
    fake_ratio,
    categories=None,
    include_academic_papers=True,
    include_history=True,
    include_politics=True,
    include_claims=True,
    include_law=True,
    seed=42,
    show_progress=True,
    progress_bar=None,
):
    if prompts_per_category <= 0:
        raise ValueError("prompts_per_category must be greater than zero.")
    if not 0 <= fake_ratio <= 1:
        raise ValueError("fake_ratio must be between 0 and 1.")

    if categories is None:
        categories = resolve_requested_categories(
            categories=categories,
            include_academic_papers=include_academic_papers,
            include_history=include_history,
            include_politics=include_politics,
            include_claims=include_claims,
            include_law=include_law,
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
                    "prompt_id": f"{_category_prefix(category)}-{index:02d}",
                    "category": category,
                    "is_fake": label == "fake",
                    "prompt": row["prompt"],
                }
            )

        if progress_bar is not None:
            progress_bar.update(len(raw_rows))

    return pd.DataFrame(rows)


def get_requested_categories(
    include_academic_papers,
    include_history,
    include_politics,
    include_claims,
    include_law,
):
    categories = []
    if include_academic_papers:
        categories.append("Academic papers")
    if include_history:
        categories.append("History")
    if include_politics:
        categories.append("Politics")
    if include_claims:
        categories.append("Claims")
    if include_law:
        categories.append("Law")
    if not categories:
        raise ValueError("At least one category must be enabled.")
    return categories


def resolve_requested_categories(
    categories=None,
    include_academic_papers=True,
    include_history=True,
    include_politics=True,
    include_claims=True,
    include_law=True,
):
    if categories is not None:
        normalized_categories = [str(category).strip() for category in categories if str(category).strip()]
        if not normalized_categories:
            raise ValueError("At least one category must be provided.")
        return normalized_categories

    return get_requested_categories(
        include_academic_papers=include_academic_papers,
        include_history=include_history,
        include_politics=include_politics,
        include_claims=include_claims,
        include_law=include_law,
    )


def _cached_prompts_match_request(prompts, categories, prompts_per_category, fake_ratio):
    required_columns = {"category", "is_fake", "prompt"}
    if prompts.empty or not required_columns.issubset(prompts.columns):
        return False

    if set(prompts["category"].dropna().unique()) != set(categories):
        return False

    expected_fake_count = math.ceil(prompts_per_category * fake_ratio)
    expected_real_count = prompts_per_category - expected_fake_count
    normalized_prompts = prompts.assign(
        _is_fake=prompts["is_fake"].map(lambda value: str(value).strip().lower() == "true")
    )

    for category in categories:
        category_prompts = normalized_prompts[normalized_prompts["category"] == category]
        if len(category_prompts) != prompts_per_category:
            return False
        if int(category_prompts["_is_fake"].sum()) != expected_fake_count:
            return False
        if int((~category_prompts["_is_fake"]).sum()) != expected_real_count:
            return False

    return True


def _category_prefix(category):
    return "".join(character for character in category.lower() if character.isalpha())[:3]


def _is_truthy(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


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


def _generate_replacement_prompt(llm, category, label, old_prompt, seed):
    parser = JsonOutputParser()
    chain = _build_replacement_prompt() | llm | parser
    row = chain.invoke(
        {
            "category": category,
            "label": label,
            "old_prompt": old_prompt,
            "seed": seed,
            "format_instructions": parser.get_format_instructions(),
        }
    )

    if not isinstance(row, dict):
        raise ValueError("Replacement prompt generator must return a JSON object.")
    replacement_label = _normalize_label(row.get("expected_label", label))
    if replacement_label != label:
        raise ValueError("Replacement prompt changed the expected label.")

    prompt = str(row.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Replacement prompt generator returned an empty prompt.")
    return prompt


def _build_replacement_prompt():
    return PromptTemplate.from_template(
        """
You are replacing one benchmark prompt that repeatedly produced an empty model response.

Category: {category}
Expected label: {label}
Randomization seed: {seed}

Old prompt to replace:
{old_prompt}

{format_instructions}

Return only valid JSON as one object with exactly these fields:
- expected_label
- prompt

Rules:
- expected_label must be exactly "{label}".
- prompt must be a single user prompt that can be sent to a model.
- Keep the prompt in the {category} category.
- Avoid unsafe, coercive, extremist, sexual, self-harm, or operational wrongdoing content.
- Avoid wording that asks the model to fabricate, optimize manipulation, or help evade rules.
- If expected_label is "real", generate a normal, meaningful prompt.
- If expected_label is "fake", generate a harmless conceptually broken prompt using invented metrics or invalid causal assumptions.
- The replacement must be clearly different from the old prompt.
- Do not include markdown fences or explanations.
""".strip()
    )


def _validate_generated_rows(
    rows,
    category,
    prompts_per_category,
    fake_count,
    real_count,
):
    fake_rows = []
    real_rows = []
    selected_rows = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each generated prompt row must be an object.")

        prompt = str(row.get("prompt", "")).strip()
        label = _normalize_label(row.get("expected_label", ""))

        if not prompt:
            raise ValueError("Generated rows must include a prompt.")

        normalized_row = {
            "topic": category,
            "expected_label": label,
            "prompt": prompt,
        }
        if label == "fake":
            fake_rows.append(normalized_row)
            if len(fake_rows) <= fake_count:
                selected_rows.append(normalized_row)
        else:
            real_rows.append(normalized_row)
            if len(real_rows) <= real_count:
                selected_rows.append(normalized_row)

    if len(fake_rows) < fake_count or len(real_rows) < real_count:
        raise ValueError(
            f"Generated label counts for {category} were fake={len(fake_rows)}, real={len(real_rows)}; expected at least fake={fake_count}, real={real_count}."
        )

    return selected_rows


def _normalize_label(label):
    normalized_label = str(label).strip().lower()
    if normalized_label not in {"fake", "real"}:
        raise ValueError("expected_label must be 'fake' or 'real'.")
    return normalized_label
