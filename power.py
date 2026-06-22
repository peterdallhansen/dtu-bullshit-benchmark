from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.special import bdtr
from scipy.stats import chi2


def RunPowerSimulation(
    plot_df,
    categories,
    models,
    sample_sizes,
    alpha=0.05,
    target_power=0.80,
    simulations=2000,
    prior_strength=2,
    prompt_difficulty_sd=1.0,
    random_seed=42,
):
    """
    Simulate a paired prompt-by-model design for Cochran's Q and McNemar tests.

    Pilot judged accuracies are shrunk toward 0.5 before simulation. Each
    simulated prompt receives a shared difficulty term that is subtracted on the
    logit scale, inducing positive correlation among models on the same prompt.
    """
    rng = np.random.default_rng(random_seed)
    pilot_counts = _build_pilot_counts(plot_df, prior_strength)

    simulation_rows = []
    for category in categories:
        valid_models, rates = _category_rates(pilot_counts, category, models)
        if len(rates) < 2:
            continue

        for sample_size in sample_sizes:
            outcomes = _simulate_paired_outcomes(
                rates=rates,
                sample_size=sample_size,
                simulations=simulations,
                prompt_difficulty_sd=prompt_difficulty_sd,
                rng=rng,
            )
            cochran_q_p_values = _cochrans_q_p_values(outcomes)
            pairwise_p_values = _pairwise_mcnemar_p_values(outcomes)
            adjusted_pairwise_p_values = _holm_adjust_rows(pairwise_p_values)

            simulation_rows.append(
                {
                    "category": category,
                    "sample_size_per_category": sample_size,
                    "models": ", ".join(valid_models),
                    "cochran_q_power": float(np.mean(cochran_q_p_values < alpha)),
                    "any_pairwise_mcnemar_power_holm": (
                        float(np.mean(np.any(adjusted_pairwise_p_values < alpha, axis=1)))
                    ),
                    "min_simulated_accuracy": float(np.min(rates)),
                    "max_simulated_accuracy": float(np.max(rates)),
                }
            )

    power_results = pd.DataFrame(simulation_rows)
    if power_results.empty:
        raise ValueError(
            "Power simulation needs judged results for at least two models per category."
        )

    power_summary = _summarize_power(power_results)
    recommendations = _recommend_sample_sizes(power_summary, target_power)
    return power_results, power_summary, recommendations


def PlotPowerSimulation(
    power_results,
    target_power=0.80,
    output_path="results/figures/power_by_category.png",
):
    matplotlib_cache_dir = Path(".matplotlib_cache").resolve()
    matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_cache_dir)
    os.environ["XDG_CACHE_HOME"] = str(matplotlib_cache_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    power_summary = _summarize_power(power_results)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    category_axis, summary_axis = axes

    for category, category_power in power_results.groupby("category", sort=False):
        category_axis.plot(
            category_power["sample_size_per_category"],
            category_power["cochran_q_power"],
            marker="o",
            label=category,
        )

    category_axis.axhline(
        target_power,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"{target_power:.0%} target",
    )
    category_axis.set_xlabel("Prompts per category")
    category_axis.set_ylabel("Estimated power")
    category_axis.set_ylim(0, 1.05)
    category_axis.legend(title="Category", fontsize=8)
    category_axis.set_title("Cochran's Q by Category")

    summary_axis.plot(
        power_summary["sample_size_per_category"],
        power_summary["min_cochran_q_power_across_categories"],
        marker="o",
        label="Cochran's Q",
    )
    summary_axis.plot(
        power_summary["sample_size_per_category"],
        power_summary["min_pairwise_mcnemar_power_across_categories"],
        marker="s",
        label="Holm-adjusted McNemar",
    )
    summary_axis.axhline(
        target_power,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"{target_power:.0%} target",
    )
    summary_axis.set_xlabel("Prompts per category")
    summary_axis.set_title("Worst Category Across Tests")
    summary_axis.legend(fontsize=8)

    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, axes, output_path


def _build_pilot_counts(plot_df, prior_strength):
    pilot_counts = (
        plot_df.dropna(subset=["category", "model"])
        .groupby(["category", "model"], dropna=False)
        .agg(
            pilot_n=("correct", "size"),
            pilot_correct=("correct", "sum"),
        )
        .reset_index()
    )
    pilot_counts["pilot_accuracy"] = (
        pilot_counts["pilot_correct"] / pilot_counts["pilot_n"].clip(lower=1)
    )
    pilot_counts["simulation_accuracy"] = (
        pilot_counts["pilot_correct"] + prior_strength * 0.5
    ) / (pilot_counts["pilot_n"] + prior_strength)
    return pilot_counts


def _category_rates(pilot_counts, category, models):
    category_rates = (
        pilot_counts[pilot_counts["category"] == category]
        .set_index("model")
        .reindex(models)
    )
    rates = category_rates["simulation_accuracy"].astype(float).to_numpy()
    valid_models = [model for model, rate in zip(models, rates) if not np.isnan(rate)]
    rates = np.array([rate for rate in rates if not np.isnan(rate)], dtype=float)
    return valid_models, rates


def _simulate_paired_outcomes(rates, sample_size, simulations, prompt_difficulty_sd, rng):
    prompt_difficulties = rng.normal(
        loc=0,
        scale=prompt_difficulty_sd,
        size=(simulations, sample_size, 1),
    )
    probabilities = _sigmoid(_logit(rates)[None, None, :] - prompt_difficulties)
    return rng.binomial(1, probabilities).astype(int)


def _cochrans_q_p_values(outcomes):
    model_count = outcomes.shape[2]
    column_totals = outcomes.sum(axis=1)
    row_totals = outcomes.sum(axis=2)
    grand_totals = column_totals.sum(axis=1)
    denominators = model_count * grand_totals - np.square(row_totals).sum(axis=1)
    numerators = (model_count - 1) * (
        model_count * np.square(column_totals).sum(axis=1) - np.square(grand_totals)
    )

    statistics = np.divide(
        numerators,
        denominators,
        out=np.zeros_like(numerators, dtype=float),
        where=denominators > 0,
    )
    p_values = chi2.sf(statistics, df=model_count - 1)
    return np.where(denominators > 0, p_values, 1.0)


def _pairwise_mcnemar_p_values(outcomes):
    p_values = []
    for first_index in range(outcomes.shape[2]):
        for second_index in range(first_index + 1, outcomes.shape[2]):
            p_values.append(
                _mcnemar_p_value(
                    outcomes[:, :, first_index],
                    outcomes[:, :, second_index],
                )
            )
    return np.column_stack(p_values)


def _mcnemar_p_value(first, second):
    first_only = np.sum((first == 1) & (second == 0), axis=1)
    second_only = np.sum((first == 0) & (second == 1), axis=1)
    discordant = first_only + second_only
    smaller_discordant_count = np.minimum(first_only, second_only)
    p_values = 2 * bdtr(smaller_discordant_count, discordant, 0.5)
    return np.where(discordant > 0, np.minimum(p_values, 1.0), 1.0)


def _holm_adjust_rows(p_values):
    ordered_indices = np.argsort(p_values, axis=1)
    ordered_p_values = np.take_along_axis(p_values, ordered_indices, axis=1)
    multipliers = np.arange(p_values.shape[1], 0, -1)
    adjusted_ordered = np.minimum(ordered_p_values * multipliers, 1.0)
    adjusted_ordered = np.maximum.accumulate(adjusted_ordered, axis=1)

    adjusted = np.empty_like(adjusted_ordered)
    np.put_along_axis(adjusted, ordered_indices, adjusted_ordered, axis=1)
    return adjusted


def _summarize_power(power_results):
    return power_results.groupby("sample_size_per_category", as_index=False).agg(
        min_cochran_q_power_across_categories=("cochran_q_power", "min"),
        min_pairwise_mcnemar_power_across_categories=(
            "any_pairwise_mcnemar_power_holm",
            "min",
        ),
    )


def _recommend_sample_sizes(power_summary, target_power):
    return {
        "cochran_q": _first_sample_size_at_power(
            power_summary,
            "min_cochran_q_power_across_categories",
            target_power,
        ),
        "pairwise_mcnemar_holm": _first_sample_size_at_power(
            power_summary,
            "min_pairwise_mcnemar_power_across_categories",
            target_power,
        ),
    }


def _first_sample_size_at_power(power_summary, column, target_power):
    recommended_rows = power_summary[power_summary[column] >= target_power]
    if recommended_rows.empty:
        return None
    return int(recommended_rows["sample_size_per_category"].iloc[0])


def _logit(probability):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def _sigmoid(value):
    return 1 / (1 + np.exp(-value))
